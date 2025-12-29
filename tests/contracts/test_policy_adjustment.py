"""
Contract tests for PolicyAdjustment schema.

T009: Validate PolicyAdjustment matches API contract
TDD: These tests MUST FAIL before implementation
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import PolicyAdjustment, AdjustmentStatus


@pytest.mark.contract
class TestPolicyAdjustmentContract:
    """Contract tests for PolicyAdjustment model."""

    def test_policy_adjustment_required_fields(self):
        """Validate required fields are enforced."""
        current_id = uuid4()
        proposed_id = uuid4()
        adjustment = PolicyAdjustment(
            current_policy_id=current_id,
            proposed_policy_id=proposed_id,
            triggering_segment="complex",
            before_metrics={"success_rate": 0.65, "avg_latency_ms": 300},
        )
        assert adjustment.adjustment_id is not None
        assert adjustment.current_policy_id == current_id
        assert adjustment.proposed_policy_id == proposed_id
        assert adjustment.triggering_segment == "complex"
        assert adjustment.before_metrics["success_rate"] == 0.65

    def test_adjustment_status_enum_values(self):
        """Validate status enum contains all expected values."""
        expected_statuses = {"proposed", "shadow_testing", "deployed", "rolled_back"}
        actual_statuses = {s.value for s in AdjustmentStatus}
        assert actual_statuses == expected_statuses

    def test_adjustment_status_default(self):
        """Validate status defaults to 'proposed'."""
        adjustment = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="factual",
            before_metrics={},
        )
        assert adjustment.status == AdjustmentStatus.PROPOSED

    def test_adjustment_after_metrics_optional(self):
        """Validate after_metrics is optional."""
        adjustment = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="complex",
            before_metrics={"success_rate": 0.65},
        )
        assert adjustment.after_metrics is None

        adjustment_with_after = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="complex",
            before_metrics={"success_rate": 0.65},
            after_metrics={"success_rate": 0.82},
        )
        assert adjustment_with_after.after_metrics["success_rate"] == 0.82

    def test_adjustment_status_transitions(self):
        """Validate status can be set to all valid values."""
        for status in AdjustmentStatus:
            adjustment = PolicyAdjustment(
                current_policy_id=uuid4(),
                proposed_policy_id=uuid4(),
                triggering_segment="factual",
                before_metrics={},
                status=status,
            )
            assert adjustment.status == status

    def test_adjustment_triggering_segment_required(self):
        """Validate triggering_segment is required."""
        adjustment = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="conversational",
            before_metrics={},
        )
        assert adjustment.triggering_segment == "conversational"

    def test_adjustment_reason_optional(self):
        """Validate reason is optional with default."""
        adjustment = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="complex",
            before_metrics={},
        )
        assert adjustment.reason == ""

        adjustment_with_reason = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="complex",
            before_metrics={},
            reason="Low success rate detected (65%)",
        )
        assert "Low success rate" in adjustment_with_reason.reason

    def test_adjustment_created_at_default(self):
        """Validate created_at defaults to now."""
        adjustment = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="factual",
            before_metrics={},
        )
        assert adjustment.created_at is not None
        assert isinstance(adjustment.created_at, datetime)

    def test_adjustment_serialization(self):
        """Validate JSON serialization/deserialization."""
        adjustment = PolicyAdjustment(
            current_policy_id=uuid4(),
            proposed_policy_id=uuid4(),
            triggering_segment="complex",
            before_metrics={"success_rate": 0.65, "top_k": 5},
            after_metrics={"success_rate": 0.82, "top_k": 8},
            status=AdjustmentStatus.DEPLOYED,
            reason="Increased top_k for complex queries",
        )
        json_data = adjustment.model_dump_json()
        restored = PolicyAdjustment.model_validate_json(json_data)
        assert restored.triggering_segment == adjustment.triggering_segment
        assert restored.status == AdjustmentStatus.DEPLOYED
        assert restored.before_metrics == adjustment.before_metrics
        assert restored.after_metrics == adjustment.after_metrics
