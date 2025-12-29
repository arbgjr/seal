"""
Contract tests for ShadowTest schema.

T010: Validate ShadowTest matches API contract
TDD: These tests MUST FAIL before implementation
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from seal.models import ShadowTest, ShadowDecision, ShadowTestMetrics


@pytest.mark.contract
class TestShadowTestContract:
    """Contract tests for ShadowTest model."""

    def test_shadow_test_required_fields(self):
        """Validate required fields are enforced."""
        adjustment_id = uuid4()
        test = ShadowTest(adjustment_id=adjustment_id)
        assert test.test_id is not None
        assert test.adjustment_id == adjustment_id
        assert test.traffic_percentage == 0.10
        assert test.start_time is not None
        assert test.duration_hours == 4

    def test_shadow_decision_enum_values(self):
        """Validate decision enum contains all expected values."""
        expected_decisions = {"deploy", "rollback", "continue"}
        actual_decisions = {d.value for d in ShadowDecision}
        assert actual_decisions == expected_decisions

    def test_shadow_test_traffic_percentage_bounds(self):
        """Validate traffic_percentage must be 0.01-0.50."""
        # Valid range
        assert ShadowTest(adjustment_id=uuid4(), traffic_percentage=0.01).traffic_percentage == 0.01
        assert ShadowTest(adjustment_id=uuid4(), traffic_percentage=0.50).traffic_percentage == 0.50

        # Invalid - too low
        with pytest.raises(ValueError):
            ShadowTest(adjustment_id=uuid4(), traffic_percentage=0.0)

        # Invalid - too high
        with pytest.raises(ValueError):
            ShadowTest(adjustment_id=uuid4(), traffic_percentage=0.60)

    def test_shadow_test_confidence_range(self):
        """Validate confidence must be 0.0-1.0."""
        test = ShadowTest(adjustment_id=uuid4(), confidence=0.95)
        assert test.confidence == 0.95

        with pytest.raises(ValueError):
            ShadowTest(adjustment_id=uuid4(), confidence=1.5)

    def test_shadow_test_is_complete_computed(self):
        """Validate is_complete computed field."""
        # Not complete - no end_time
        running = ShadowTest(adjustment_id=uuid4())
        assert running.is_complete is False

        # Not complete - no decision
        ended_no_decision = ShadowTest(
            adjustment_id=uuid4(),
            end_time=datetime.utcnow(),
        )
        assert ended_no_decision.is_complete is False

        # Complete
        complete = ShadowTest(
            adjustment_id=uuid4(),
            end_time=datetime.utcnow(),
            decision=ShadowDecision.DEPLOY,
        )
        assert complete.is_complete is True

    def test_shadow_test_is_significant_computed(self):
        """Validate is_significant requires 95% confidence."""
        not_significant = ShadowTest(adjustment_id=uuid4(), confidence=0.94)
        significant = ShadowTest(adjustment_id=uuid4(), confidence=0.95)
        very_significant = ShadowTest(adjustment_id=uuid4(), confidence=0.99)

        assert not_significant.is_significant is False
        assert significant.is_significant is True
        assert very_significant.is_significant is True

    def test_shadow_test_improvement_computed(self):
        """Validate improvement calculation."""
        test = ShadowTest(
            adjustment_id=uuid4(),
            control_metrics=ShadowTestMetrics(
                request_count=100,
                success_count=70,
                failure_count=30,
            ),
            variant_metrics=ShadowTestMetrics(
                request_count=100,
                success_count=85,
                failure_count=15,
            ),
        )
        # Improvement = 0.85 - 0.70 = 0.15
        assert abs(test.improvement - 0.15) < 0.001

    def test_shadow_test_decision_optional(self):
        """Validate decision is optional (None while running)."""
        running = ShadowTest(adjustment_id=uuid4())
        assert running.decision is None

        completed = ShadowTest(
            adjustment_id=uuid4(),
            decision=ShadowDecision.DEPLOY,
        )
        assert completed.decision == ShadowDecision.DEPLOY

    def test_shadow_test_p_value_optional(self):
        """Validate p_value is optional."""
        test = ShadowTest(adjustment_id=uuid4())
        assert test.p_value is None

        test_with_pvalue = ShadowTest(adjustment_id=uuid4(), p_value=0.03)
        assert test_with_pvalue.p_value == 0.03

    def test_shadow_test_serialization(self):
        """Validate JSON serialization/deserialization."""
        test = ShadowTest(
            adjustment_id=uuid4(),
            traffic_percentage=0.15,
            duration_hours=6,
            confidence=0.97,
            decision=ShadowDecision.DEPLOY,
        )
        json_data = test.model_dump_json()
        restored = ShadowTest.model_validate_json(json_data)
        assert restored.traffic_percentage == 0.15
        assert restored.duration_hours == 6
        assert restored.confidence == 0.97
        assert restored.decision == ShadowDecision.DEPLOY


@pytest.mark.contract
class TestShadowTestMetricsContract:
    """Contract tests for ShadowTestMetrics model."""

    def test_metrics_defaults(self):
        """Validate default values."""
        metrics = ShadowTestMetrics()
        assert metrics.request_count == 0
        assert metrics.success_count == 0
        assert metrics.failure_count == 0
        assert metrics.total_latency_ms == 0.0

    def test_metrics_success_rate_computed(self):
        """Validate success_rate calculation."""
        metrics = ShadowTestMetrics(
            request_count=100,
            success_count=80,
            failure_count=20,
            total_latency_ms=15000.0,
        )
        assert metrics.success_rate == 0.8

    def test_metrics_success_rate_zero_division(self):
        """Validate success_rate handles zero division."""
        metrics = ShadowTestMetrics()
        assert metrics.success_rate == 0.0

    def test_metrics_avg_latency_computed(self):
        """Validate avg_latency_ms calculation."""
        metrics = ShadowTestMetrics(
            request_count=100,
            success_count=80,
            failure_count=20,
            total_latency_ms=15000.0,
        )
        assert metrics.avg_latency_ms == 150.0

    def test_metrics_avg_latency_zero_division(self):
        """Validate avg_latency_ms handles zero division."""
        metrics = ShadowTestMetrics()
        assert metrics.avg_latency_ms == 0.0
