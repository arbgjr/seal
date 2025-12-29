"""
Contract tests for QuerySegment schema.

T007: Validate QuerySegment matches API contract
TDD: These tests MUST FAIL before implementation
"""

import pytest
from datetime import datetime, timedelta

from seal.models import QuerySegment, QueryType


@pytest.mark.contract
class TestQuerySegmentContract:
    """Contract tests for QuerySegment model."""

    def test_query_segment_required_fields(self):
        """Validate required fields are enforced."""
        now = datetime.utcnow()
        segment = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=100,
            thumbs_up_count=80,
            thumbs_down_count=10,
            avg_quality=0.85,
            avg_latency_ms=200.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        assert segment.query_type == QueryType.FACTUAL
        assert segment.total_count == 100
        assert segment.thumbs_up_count == 80
        assert segment.thumbs_down_count == 10

    def test_query_type_enum_values(self):
        """Validate query_type enum contains all expected values."""
        expected_types = {"factual", "conversational", "complex"}
        actual_types = {qt.value for qt in QueryType}
        assert actual_types == expected_types

    def test_success_rate_calculation(self):
        """Validate success_rate computed correctly."""
        now = datetime.utcnow()
        segment = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=100,
            thumbs_up_count=80,
            thumbs_down_count=20,
            avg_quality=0.8,
            avg_latency_ms=150.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        # success_rate = 80 / (80 + 20) = 0.8
        assert segment.success_rate == 0.8

    def test_success_rate_zero_explicit_feedback(self):
        """Validate success_rate is 0.0 when no explicit feedback."""
        now = datetime.utcnow()
        segment = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=50,
            thumbs_up_count=0,
            thumbs_down_count=0,
            neutral_count=50,
            avg_quality=0.7,
            avg_latency_ms=150.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        assert segment.success_rate == 0.0

    def test_success_rate_bounds(self):
        """Validate success_rate stays within 0.0-1.0."""
        now = datetime.utcnow()
        # All positive
        all_positive = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=100,
            thumbs_up_count=100,
            thumbs_down_count=0,
            avg_quality=1.0,
            avg_latency_ms=100.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        assert all_positive.success_rate == 1.0

        # All negative
        all_negative = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=100,
            thumbs_up_count=0,
            thumbs_down_count=100,
            avg_quality=0.0,
            avg_latency_ms=100.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        assert all_negative.success_rate == 0.0

    def test_has_sufficient_data_computed(self):
        """Validate has_sufficient_data requires 30+ samples."""
        now = datetime.utcnow()
        insufficient = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=29,
            thumbs_up_count=20,
            thumbs_down_count=5,
            avg_quality=0.8,
            avg_latency_ms=150.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        sufficient = QuerySegment(
            query_type=QueryType.FACTUAL,
            total_count=30,
            thumbs_up_count=20,
            thumbs_down_count=5,
            avg_quality=0.8,
            avg_latency_ms=150.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        assert insufficient.has_sufficient_data is False
        assert sufficient.has_sufficient_data is True

    def test_query_segment_all_query_types(self):
        """Validate segment creation for all query types."""
        now = datetime.utcnow()
        for query_type in QueryType:
            segment = QuerySegment(
                query_type=query_type,
                total_count=50,
                thumbs_up_count=35,
                thumbs_down_count=10,
                avg_quality=0.75,
                avg_latency_ms=200.0,
                window_start=now - timedelta(hours=24),
                window_end=now,
            )
            assert segment.query_type == query_type

    def test_query_segment_serialization(self):
        """Validate JSON serialization/deserialization."""
        now = datetime.utcnow()
        segment = QuerySegment(
            query_type=QueryType.COMPLEX,
            total_count=100,
            thumbs_up_count=60,
            thumbs_down_count=30,
            avg_quality=0.7,
            avg_latency_ms=300.0,
            window_start=now - timedelta(hours=24),
            window_end=now,
        )
        json_data = segment.model_dump_json()
        restored = QuerySegment.model_validate_json(json_data)
        assert restored.query_type == segment.query_type
        assert restored.success_rate == segment.success_rate
