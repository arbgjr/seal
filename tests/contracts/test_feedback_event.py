"""
Contract tests for FeedbackEvent schema.

T006: Validate FeedbackEvent matches API contract
TDD: These tests MUST FAIL before implementation
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import FeedbackEvent, FeedbackType, QueryType, ReflectionTokens


@pytest.mark.contract
class TestFeedbackEventContract:
    """Contract tests for FeedbackEvent model."""

    def test_feedback_event_required_fields(self):
        """Validate required fields are enforced."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test query",
            answer="test answer",
            feedback_type=FeedbackType.THUMBS_UP,
            latency_ms=150.0,
        )
        assert event.id is not None
        assert event.session_id is not None
        assert event.query == "test query"
        assert event.answer == "test answer"
        assert event.feedback_type == FeedbackType.THUMBS_UP
        assert event.latency_ms == 150.0
        assert event.timestamp is not None

    def test_feedback_type_enum_values(self):
        """Validate feedback_type enum contains all expected values."""
        expected_types = {"thumbs_up", "thumbs_down", "follow_up", "reformulation", "abandon"}
        actual_types = {ft.value for ft in FeedbackType}
        assert actual_types == expected_types

    def test_feedback_event_optional_fields(self):
        """Validate optional fields default correctly."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_UP,
            latency_ms=100.0,
        )
        assert event.feedback_value is None
        assert event.reflection_tokens is None
        assert event.query_type is None
        assert event.tenant_id is None
        assert event.cost_usd == 0.0

    def test_feedback_event_with_reflection_tokens(self):
        """Validate reflection tokens integration from Self-RAG."""
        tokens = ReflectionTokens(isrel=0.9, issup=0.85, utility=0.95)
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_UP,
            latency_ms=100.0,
            reflection_tokens=tokens,
        )
        assert event.reflection_tokens is not None
        assert event.reflection_tokens.isrel == 0.9
        assert event.reflection_tokens.issup == 0.85
        assert event.reflection_tokens.utility == 0.95

    def test_feedback_event_is_positive_computed(self):
        """Validate is_positive computed field."""
        positive = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_UP,
            latency_ms=100.0,
        )
        negative = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_DOWN,
            latency_ms=100.0,
        )
        assert positive.is_positive is True
        assert negative.is_positive is False

    def test_feedback_event_is_negative_computed(self):
        """Validate is_negative computed field."""
        thumbs_down = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_DOWN,
            latency_ms=100.0,
        )
        abandon = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.ABANDON,
            latency_ms=100.0,
        )
        neutral = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.FOLLOW_UP,
            latency_ms=100.0,
        )
        assert thumbs_down.is_negative is True
        assert abandon.is_negative is True
        assert neutral.is_negative is False

    def test_feedback_event_with_query_type(self):
        """Validate query type classification."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test",
            answer="test",
            feedback_type=FeedbackType.THUMBS_UP,
            latency_ms=100.0,
            query_type=QueryType.COMPLEX,
        )
        assert event.query_type == QueryType.COMPLEX

    def test_feedback_event_latency_validation(self):
        """Validate latency_ms must be non-negative."""
        with pytest.raises(ValueError):
            FeedbackEvent(
                session_id=uuid4(),
                query="test",
                answer="test",
                feedback_type=FeedbackType.THUMBS_UP,
                latency_ms=-1.0,  # Invalid
            )

    def test_feedback_event_serialization(self):
        """Validate JSON serialization/deserialization."""
        event = FeedbackEvent(
            session_id=uuid4(),
            query="test query",
            answer="test answer",
            feedback_type=FeedbackType.THUMBS_UP,
            latency_ms=150.0,
            cost_usd=0.001,
        )
        json_data = event.model_dump_json()
        restored = FeedbackEvent.model_validate_json(json_data)
        assert restored.query == event.query
        assert restored.feedback_type == event.feedback_type
