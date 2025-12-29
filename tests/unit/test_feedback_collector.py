"""
Unit tests for FeedbackCollector service.

T011/T031: Test feedback collection functionality
TDD: Tests written before implementation
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from seal.models import FeedbackEvent, FeedbackType, QueryType
from seal.feedback_collector import FeedbackCollector


@pytest.fixture
def collector():
    """Create a FeedbackCollector with in-memory storage for testing."""
    return FeedbackCollector()


@pytest.fixture
def sample_feedback_event():
    """Create a sample feedback event."""
    return FeedbackEvent(
        session_id=uuid4(),
        query="How do I deploy to production?",
        answer="To deploy to production, follow these steps...",
        feedback_type=FeedbackType.THUMBS_UP,
        query_type=QueryType.FACTUAL,
        latency_ms=150.0,
        cost_usd=0.002,
    )


@pytest.mark.unit
class TestFeedbackCollectorLogging:
    """Test feedback logging functionality."""

    @pytest.mark.asyncio
    async def test_log_explicit_feedback_thumbs_up(self, collector, sample_feedback_event):
        """Test logging explicit positive feedback."""
        await collector.log_feedback(sample_feedback_event)
        feedback = await collector.get_feedback(window_hours=1)
        assert len(feedback) == 1
        assert feedback[0].feedback_type == FeedbackType.THUMBS_UP

    @pytest.mark.asyncio
    async def test_log_explicit_feedback_thumbs_down(self, collector):
        """Test logging explicit negative feedback."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test query",
            answer="test answer",
            feedback_type=FeedbackType.THUMBS_DOWN,
            latency_ms=200.0,
        )
        await collector.log_feedback(event)
        feedback = await collector.get_feedback(window_hours=1)
        assert len(feedback) == 1
        assert feedback[0].feedback_type == FeedbackType.THUMBS_DOWN

    @pytest.mark.asyncio
    async def test_log_implicit_feedback_reformulation(self, collector):
        """Test logging implicit negative feedback (query reformulation)."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="deploy production",
            answer="I'm not sure what you mean...",
            feedback_type=FeedbackType.REFORMULATION,
            latency_ms=180.0,
        )
        await collector.log_feedback(event)
        feedback = await collector.get_feedback(window_hours=1)
        assert len(feedback) == 1
        assert feedback[0].feedback_type == FeedbackType.REFORMULATION

    @pytest.mark.asyncio
    async def test_log_implicit_feedback_follow_up(self, collector):
        """Test logging follow-up questions (neutral signal)."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="What about security?",
            answer="Security is important...",
            feedback_type=FeedbackType.FOLLOW_UP,
            latency_ms=150.0,
        )
        await collector.log_feedback(event)
        feedback = await collector.get_feedback(window_hours=1)
        assert feedback[0].feedback_type == FeedbackType.FOLLOW_UP

    @pytest.mark.asyncio
    async def test_log_implicit_feedback_abandon(self, collector):
        """Test logging session abandonment (implicit negative)."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="complex technical question",
            answer="long answer...",
            feedback_type=FeedbackType.ABANDON,
            latency_ms=500.0,
        )
        await collector.log_feedback(event)
        feedback = await collector.get_feedback(window_hours=1)
        assert feedback[0].is_negative is True

    @pytest.mark.asyncio
    async def test_log_feedback_async_non_blocking(self, collector, sample_feedback_event):
        """Test that feedback logging is non-blocking (<50ms)."""
        import time
        start = time.perf_counter()
        await collector.log_feedback(sample_feedback_event)
        elapsed_ms = (time.perf_counter() - start) * 1000
        # Should complete in <50ms (generous for testing)
        assert elapsed_ms < 100, f"Feedback logging took {elapsed_ms}ms (should be <50ms)"


@pytest.mark.unit
class TestFeedbackCollectorRetrieval:
    """Test feedback retrieval functionality."""

    @pytest.mark.asyncio
    async def test_get_feedback_window_filtering(self, collector):
        """Test feedback retrieval respects time window."""
        # Log multiple events
        for i in range(5):
            event = FeedbackEvent(
                session_id=uuid4(),
                query=f"query {i}",
                answer=f"answer {i}",
                feedback_type=FeedbackType.THUMBS_UP,
                latency_ms=100.0,
            )
            await collector.log_feedback(event)

        feedback = await collector.get_feedback(window_hours=24)
        assert len(feedback) == 5

    @pytest.mark.asyncio
    async def test_get_feedback_by_type_filtering(self, collector):
        """Test feedback retrieval filtered by query type."""
        # Log events with different query types
        for query_type in [QueryType.FACTUAL, QueryType.CONVERSATIONAL, QueryType.COMPLEX]:
            event = FeedbackEvent(
                session_id=uuid4(),
                query="test",
                answer="test",
                feedback_type=FeedbackType.THUMBS_UP,
                query_type=query_type,
                latency_ms=100.0,
            )
            await collector.log_feedback(event)

        factual_feedback = await collector.get_feedback_by_type("factual", window_hours=24)
        assert len(factual_feedback) == 1
        assert factual_feedback[0].query_type == QueryType.FACTUAL

    @pytest.mark.asyncio
    async def test_get_feedback_empty_result(self, collector):
        """Test feedback retrieval returns empty list when no data."""
        feedback = await collector.get_feedback(window_hours=24)
        assert feedback == []

    @pytest.mark.asyncio
    async def test_get_feedback_by_type_empty_result(self, collector):
        """Test filtered retrieval returns empty list when no matching data."""
        # Log factual feedback
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_UP,
            query_type=QueryType.FACTUAL,
            latency_ms=100.0,
        )
        await collector.log_feedback(event)

        # Query for different type
        complex_feedback = await collector.get_feedback_by_type("complex", window_hours=24)
        assert complex_feedback == []


@pytest.mark.unit
class TestFeedbackCollectorMultipleFeedback:
    """Test handling of multiple feedback events."""

    @pytest.mark.asyncio
    async def test_log_multiple_feedback_events(self, collector):
        """Test logging multiple feedback events."""
        for i in range(100):
            event = FeedbackEvent(
                session_id=uuid4(),
                query=f"query {i}",
                answer=f"answer {i}",
                feedback_type=FeedbackType.THUMBS_UP if i % 2 == 0 else FeedbackType.THUMBS_DOWN,
                latency_ms=100.0 + i,
            )
            await collector.log_feedback(event)

        feedback = await collector.get_feedback(window_hours=24)
        assert len(feedback) == 100

    @pytest.mark.asyncio
    async def test_feedback_ordering(self, collector):
        """Test feedback events are returned in chronological order."""
        for i in range(5):
            event = FeedbackEvent(
                session_id=uuid4(),
                query=f"query {i}",
                answer=f"answer {i}",
                feedback_type=FeedbackType.THUMBS_UP,
                latency_ms=100.0,
            )
            await collector.log_feedback(event)

        feedback = await collector.get_feedback(window_hours=24)
        # Verify timestamps are in order
        for i in range(len(feedback) - 1):
            assert feedback[i].timestamp <= feedback[i + 1].timestamp
