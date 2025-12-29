"""
Unit tests for SegmentAnalyzer service.

T012/T032: Test segment analysis functionality
TDD: Tests written before implementation
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from seal.models import FeedbackEvent, FeedbackType, QueryType, QuerySegment
from seal.segment_analyzer import SegmentAnalyzer
from seal.feedback_collector import FeedbackCollector
from seal.exceptions import InsufficientDataError


@pytest.fixture
def collector():
    """Create a FeedbackCollector with test data."""
    return FeedbackCollector()


@pytest.fixture
def analyzer(collector):
    """Create a SegmentAnalyzer with the test collector."""
    return SegmentAnalyzer(feedback_collector=collector)


async def populate_feedback(collector, query_type: QueryType, thumbs_up: int, thumbs_down: int):
    """Helper to populate feedback for a query type."""
    for i in range(thumbs_up):
        event = FeedbackEvent(
            session_id=uuid4(),
            query=f"query {i}",
            answer=f"answer {i}",
            feedback_type=FeedbackType.THUMBS_UP,
            query_type=query_type,
            latency_ms=150.0,
        )
        await collector.log_feedback(event)

    for i in range(thumbs_down):
        event = FeedbackEvent(
            session_id=uuid4(),
            query=f"query {thumbs_up + i}",
            answer=f"answer {thumbs_up + i}",
            feedback_type=FeedbackType.THUMBS_DOWN,
            query_type=query_type,
            latency_ms=200.0,
        )
        await collector.log_feedback(event)


@pytest.mark.unit
class TestSegmentAnalyzerAggregation:
    """Test segment aggregation functionality."""

    @pytest.mark.asyncio
    async def test_analyze_segments_single_type(self, collector, analyzer):
        """Test analyzing segments with single query type."""
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=80, thumbs_down=20)

        segments = await analyzer.analyze_segments(window_hours=24)
        assert len(segments) == 1
        assert segments[0].query_type == QueryType.FACTUAL
        assert segments[0].total_count == 100
        assert segments[0].thumbs_up_count == 80
        assert segments[0].thumbs_down_count == 20

    @pytest.mark.asyncio
    async def test_analyze_segments_multiple_types(self, collector, analyzer):
        """Test analyzing segments with multiple query types."""
        await populate_feedback(collector, QueryType.FACTUAL, 70, 10)
        await populate_feedback(collector, QueryType.CONVERSATIONAL, 50, 20)
        await populate_feedback(collector, QueryType.COMPLEX, 40, 30)

        segments = await analyzer.analyze_segments(window_hours=24)
        assert len(segments) == 3

        # Find each segment
        factual = next(s for s in segments if s.query_type == QueryType.FACTUAL)
        conversational = next(s for s in segments if s.query_type == QueryType.CONVERSATIONAL)
        complex_seg = next(s for s in segments if s.query_type == QueryType.COMPLEX)

        assert factual.total_count == 80
        assert conversational.total_count == 70
        assert complex_seg.total_count == 70

    @pytest.mark.asyncio
    async def test_analyze_segments_success_rate_calculation(self, collector, analyzer):
        """Test success rate is calculated correctly."""
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=80, thumbs_down=20)

        segments = await analyzer.analyze_segments(window_hours=24)
        assert len(segments) == 1
        # Success rate = 80 / 100 = 0.8
        assert segments[0].success_rate == 0.8

    @pytest.mark.asyncio
    async def test_analyze_segments_empty_data(self, collector, analyzer):
        """Test analyzing with no feedback data."""
        segments = await analyzer.analyze_segments(window_hours=24)
        assert segments == []


@pytest.mark.unit
class TestSegmentAnalyzerUnderperformingDetection:
    """Test underperforming segment detection."""

    @pytest.mark.asyncio
    async def test_detect_underperforming_below_threshold(self, collector, analyzer):
        """Test detection of segments below 70% threshold."""
        # 60% success rate (below 70%)
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=60, thumbs_down=40)

        underperforming = await analyzer.detect_underperforming(threshold=0.70, min_samples=30)
        assert len(underperforming) == 1
        assert underperforming[0].query_type == QueryType.COMPLEX
        assert underperforming[0].success_rate == 0.6

    @pytest.mark.asyncio
    async def test_detect_underperforming_above_threshold(self, collector, analyzer):
        """Test no detection when above threshold."""
        # 80% success rate (above 70%)
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=80, thumbs_down=20)

        underperforming = await analyzer.detect_underperforming(threshold=0.70, min_samples=30)
        assert len(underperforming) == 0

    @pytest.mark.asyncio
    async def test_detect_underperforming_mixed_segments(self, collector, analyzer):
        """Test detection with mixed performing segments."""
        # Good segment (80%)
        await populate_feedback(collector, QueryType.FACTUAL, 80, 20)
        # Bad segment (50%)
        await populate_feedback(collector, QueryType.COMPLEX, 50, 50)
        # OK segment (75%)
        await populate_feedback(collector, QueryType.CONVERSATIONAL, 75, 25)

        underperforming = await analyzer.detect_underperforming(threshold=0.70, min_samples=30)
        assert len(underperforming) == 1
        assert underperforming[0].query_type == QueryType.COMPLEX

    @pytest.mark.asyncio
    async def test_detect_underperforming_minimum_samples(self, collector, analyzer):
        """Test minimum samples requirement for detection."""
        # Only 20 samples (below min 30)
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=10, thumbs_down=10)

        underperforming = await analyzer.detect_underperforming(threshold=0.70, min_samples=30)
        # Should not detect even though success rate is 50%
        assert len(underperforming) == 0

    @pytest.mark.asyncio
    async def test_detect_underperforming_exactly_at_threshold(self, collector, analyzer):
        """Test detection when exactly at threshold."""
        # Exactly 70% success rate
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=70, thumbs_down=30)

        # Should NOT be detected (threshold is <70%, not <=70%)
        underperforming = await analyzer.detect_underperforming(threshold=0.70, min_samples=30)
        assert len(underperforming) == 0

    @pytest.mark.asyncio
    async def test_detect_underperforming_custom_threshold(self, collector, analyzer):
        """Test detection with custom threshold."""
        # 80% success rate
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=80, thumbs_down=20)

        # Custom threshold of 90%
        underperforming = await analyzer.detect_underperforming(threshold=0.90, min_samples=30)
        assert len(underperforming) == 1


@pytest.mark.unit
class TestSegmentAnalyzerEdgeCases:
    """Test edge cases in segment analysis."""

    @pytest.mark.asyncio
    async def test_analyze_with_only_neutral_feedback(self, collector, analyzer):
        """Test handling segments with only neutral feedback."""
        # Only follow-up questions, no thumbs up/down
        for i in range(50):
            event = FeedbackEvent(
                session_id=uuid4(),
                query=f"query {i}",
                answer=f"answer {i}",
                feedback_type=FeedbackType.FOLLOW_UP,
                query_type=QueryType.CONVERSATIONAL,
                latency_ms=150.0,
            )
            await collector.log_feedback(event)

        segments = await analyzer.analyze_segments(window_hours=24)
        assert len(segments) == 1
        # Success rate should be 0 (no explicit feedback)
        assert segments[0].success_rate == 0.0
        assert segments[0].neutral_count == 50

    @pytest.mark.asyncio
    async def test_analyze_single_feedback_event(self, collector, analyzer):
        """Test handling single feedback event."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_UP,
            query_type=QueryType.FACTUAL,
            latency_ms=100.0,
        )
        await collector.log_feedback(event)

        segments = await analyzer.analyze_segments(window_hours=24)
        assert len(segments) == 1
        assert segments[0].total_count == 1
        assert segments[0].has_sufficient_data is False

    @pytest.mark.asyncio
    async def test_analyze_mixed_feedback_types(self, collector, analyzer):
        """Test handling mixed explicit and implicit feedback."""
        # Mix of all feedback types
        for ft in FeedbackType:
            for i in range(10):
                event = FeedbackEvent(
                    session_id=uuid4(),
                    query=f"query {ft.value} {i}",
                    answer=f"answer {i}",
                    feedback_type=ft,
                    query_type=QueryType.COMPLEX,
                    latency_ms=150.0,
                )
                await collector.log_feedback(event)

        segments = await analyzer.analyze_segments(window_hours=24)
        assert len(segments) == 1
        assert segments[0].total_count == 50  # 5 types * 10 each
        assert segments[0].thumbs_up_count == 10
        assert segments[0].thumbs_down_count == 10
