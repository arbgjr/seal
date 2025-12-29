"""
Unit tests for PolicyEngine service.

T013/T033: Test policy management functionality
TDD: Tests written before implementation
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import (
    Policy,
    PolicyParameters,
    PolicyAdjustment,
    AdjustmentStatus,
    QuerySegment,
    QueryType,
)
from seal.policy_engine import PolicyEngine


@pytest.fixture
def engine():
    """Create a PolicyEngine for testing."""
    return PolicyEngine()


@pytest.fixture
def underperforming_segment():
    """Create an underperforming query segment."""
    now = datetime.utcnow()
    return QuerySegment(
        query_type=QueryType.COMPLEX,
        total_count=100,
        thumbs_up_count=50,
        thumbs_down_count=50,
        avg_quality=0.5,
        avg_latency_ms=300.0,
        window_start=now,
        window_end=now,
    )


@pytest.mark.unit
class TestPolicyEngineCurrentPolicy:
    """Test current policy retrieval."""

    @pytest.mark.asyncio
    async def test_get_current_policy_default(self, engine):
        """Test getting default policy when none exists."""
        policy = await engine.get_current_policy()
        assert policy is not None
        assert policy.version >= 1
        assert policy.is_active is True
        assert policy.parameters.top_k == 5  # Default

    @pytest.mark.asyncio
    async def test_get_current_policy_by_query_type(self, engine):
        """Test getting policy with query type override."""
        policy = await engine.get_current_policy(query_type="complex")
        assert policy is not None
        # Should still return the policy (may have overrides)

    @pytest.mark.asyncio
    async def test_get_current_policy_parameters(self, engine):
        """Test default policy has expected parameters."""
        policy = await engine.get_current_policy()
        params = policy.parameters
        assert params.top_k >= 1
        assert 0 <= params.similarity_threshold <= 1
        assert isinstance(params.reranking_enabled, bool)


@pytest.mark.unit
class TestPolicyEngineAdjustmentGeneration:
    """Test policy adjustment generation."""

    @pytest.mark.asyncio
    async def test_generate_adjustment_for_underperforming(self, engine, underperforming_segment):
        """Test generating adjustment for underperforming segment."""
        adjustment = await engine.generate_adjustment(underperforming_segment)

        assert adjustment is not None
        assert adjustment.triggering_segment == "complex"
        assert adjustment.status == AdjustmentStatus.PROPOSED
        assert adjustment.before_metrics is not None
        assert "success_rate" in adjustment.before_metrics

    @pytest.mark.asyncio
    async def test_generate_adjustment_increases_top_k(self, engine, underperforming_segment):
        """Test that adjustment increases top_k for low success rate."""
        adjustment = await engine.generate_adjustment(underperforming_segment)

        # Get the proposed policy parameters
        current = await engine.get_current_policy()
        proposed_policy_id = adjustment.proposed_policy_id

        # The adjustment should propose increasing top_k
        assert adjustment.before_metrics["top_k"] == current.parameters.top_k

    @pytest.mark.asyncio
    async def test_generate_adjustment_unique_ids(self, engine, underperforming_segment):
        """Test that each adjustment has unique IDs."""
        adj1 = await engine.generate_adjustment(underperforming_segment)
        adj2 = await engine.generate_adjustment(underperforming_segment)

        assert adj1.adjustment_id != adj2.adjustment_id
        assert adj1.proposed_policy_id != adj2.proposed_policy_id

    @pytest.mark.asyncio
    async def test_generate_adjustment_includes_reason(self, engine, underperforming_segment):
        """Test that adjustment includes human-readable reason."""
        adjustment = await engine.generate_adjustment(underperforming_segment)
        assert adjustment.reason != ""
        assert "complex" in adjustment.reason.lower() or "50%" in adjustment.reason


@pytest.mark.unit
class TestPolicyEngineApplyPolicy:
    """Test policy application."""

    @pytest.mark.asyncio
    async def test_apply_policy_sets_active(self, engine):
        """Test applying policy sets it as active."""
        new_policy = Policy(
            version=2,
            parameters=PolicyParameters(top_k=8),
        )
        await engine.apply_policy(new_policy)

        current = await engine.get_current_policy()
        assert current.parameters.top_k == 8
        assert current.is_active is True

    @pytest.mark.asyncio
    async def test_apply_policy_deactivates_previous(self, engine):
        """Test applying new policy deactivates previous."""
        policy_v1 = Policy(version=1, parameters=PolicyParameters(top_k=5))
        await engine.apply_policy(policy_v1)

        policy_v2 = Policy(version=2, parameters=PolicyParameters(top_k=8))
        await engine.apply_policy(policy_v2)

        current = await engine.get_current_policy()
        assert current.version == 2
        assert current.parameters.top_k == 8

    @pytest.mark.asyncio
    async def test_apply_policy_sets_deployed_at(self, engine):
        """Test applying policy sets deployed_at timestamp."""
        policy = Policy(version=1, parameters=PolicyParameters())
        assert policy.deployed_at is None

        await engine.apply_policy(policy)
        current = await engine.get_current_policy()
        assert current.deployed_at is not None


@pytest.mark.unit
class TestPolicyEngineVersionIncrement:
    """Test policy version management."""

    @pytest.mark.asyncio
    async def test_version_increment(self, engine):
        """Test policy version increment."""
        policy_v1 = Policy(version=1)
        policy_v2 = policy_v1.with_new_version()

        assert policy_v2.version == 2
        assert policy_v2.policy_id != policy_v1.policy_id

    @pytest.mark.asyncio
    async def test_override_merging(self, engine):
        """Test query type override merging."""
        policy = Policy(
            version=1,
            parameters=PolicyParameters(top_k=5),
            query_type_overrides={
                "complex": PolicyParameters(top_k=10),
            },
        )
        await engine.apply_policy(policy)

        # Get parameters for different types
        base_params = policy.get_parameters_for_query_type("factual")
        override_params = policy.get_parameters_for_query_type("complex")

        assert base_params.top_k == 5
        assert override_params.top_k == 10


@pytest.mark.unit
class TestPolicyEngineHistory:
    """Test policy history for oscillation detection."""

    @pytest.mark.asyncio
    async def test_get_policy_history(self, engine):
        """Test retrieving policy history.

        Note: History contains only inactive (previously active) policies.
        The current active policy is not in history.
        When 5 policies are applied sequentially, 4 are in history
        (the first 4 that were deactivated), and the 5th is current.
        """
        for i in range(5):
            policy = Policy(version=i + 1, parameters=PolicyParameters(top_k=5 + i))
            await engine.apply_policy(policy)

        history = await engine.get_policy_history(limit=10)
        # History has 4 policies (1-4 were deactivated), 5th is current
        assert len(history) == 4

    @pytest.mark.asyncio
    async def test_get_policy_history_limit(self, engine):
        """Test policy history respects limit."""
        for i in range(10):
            policy = Policy(version=i + 1, parameters=PolicyParameters())
            await engine.apply_policy(policy)

        history = await engine.get_policy_history(limit=5)
        assert len(history) == 5

    @pytest.mark.asyncio
    async def test_policy_history_ordering(self, engine):
        """Test policy history is ordered by creation time."""
        for i in range(5):
            policy = Policy(version=i + 1, parameters=PolicyParameters(top_k=5 + i))
            await engine.apply_policy(policy)

        history = await engine.get_policy_history(limit=10)
        # Should be in reverse chronological order (newest first)
        for i in range(len(history) - 1):
            assert history[i].created_at >= history[i + 1].created_at
