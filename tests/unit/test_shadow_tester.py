"""
Unit tests for ShadowTester service.

T014/T034: Test shadow testing functionality
TDD: Tests written before implementation
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from seal.models import (
    PolicyAdjustment,
    AdjustmentStatus,
    ShadowTest,
    ShadowDecision,
    ShadowTestMetrics,
)
from seal.shadow_tester import ShadowTester


@pytest.fixture
def tester():
    """Create a ShadowTester for testing."""
    return ShadowTester()


@pytest.fixture
def sample_adjustment():
    """Create a sample policy adjustment."""
    return PolicyAdjustment(
        current_policy_id=uuid4(),
        proposed_policy_id=uuid4(),
        triggering_segment="complex",
        before_metrics={"success_rate": 0.65, "top_k": 5},
    )


@pytest.mark.unit
class TestShadowTesterStart:
    """Test shadow test initiation."""

    @pytest.mark.asyncio
    async def test_start_shadow_test(self, tester, sample_adjustment):
        """Test starting a shadow test."""
        test = await tester.start_shadow_test(sample_adjustment)

        assert test is not None
        assert test.adjustment_id == sample_adjustment.adjustment_id
        assert test.traffic_percentage == 0.10  # Default
        assert test.decision is None
        assert test.is_complete is False

    @pytest.mark.asyncio
    async def test_start_shadow_test_custom_traffic(self, tester, sample_adjustment):
        """Test starting shadow test with custom traffic percentage."""
        test = await tester.start_shadow_test(
            sample_adjustment,
            traffic_pct=0.20,
        )
        assert test.traffic_percentage == 0.20

    @pytest.mark.asyncio
    async def test_start_shadow_test_custom_duration(self, tester, sample_adjustment):
        """Test starting shadow test with custom duration."""
        test = await tester.start_shadow_test(
            sample_adjustment,
            duration_hours=8,
        )
        assert test.duration_hours == 8

    @pytest.mark.asyncio
    async def test_start_shadow_test_initializes_metrics(self, tester, sample_adjustment):
        """Test shadow test initializes with empty metrics."""
        test = await tester.start_shadow_test(sample_adjustment)

        assert test.control_metrics.request_count == 0
        assert test.variant_metrics.request_count == 0
        assert test.confidence == 0.0


@pytest.mark.unit
class TestShadowTesterRouting:
    """Test traffic routing to shadow policy."""

    @pytest.mark.asyncio
    async def test_should_route_to_shadow_consistency(self, tester, sample_adjustment):
        """Test routing decision is consistent for same session."""
        await tester.start_shadow_test(sample_adjustment, traffic_pct=0.10)

        session_id = uuid4()
        decision1 = await tester.should_route_to_shadow(session_id)
        decision2 = await tester.should_route_to_shadow(session_id)

        # Same session should always get same routing
        assert decision1 == decision2

    @pytest.mark.asyncio
    async def test_should_route_to_shadow_distribution(self, tester, sample_adjustment):
        """Test routing roughly matches traffic percentage."""
        await tester.start_shadow_test(sample_adjustment, traffic_pct=0.10)

        shadow_count = 0
        total = 1000
        for _ in range(total):
            session_id = uuid4()
            if await tester.should_route_to_shadow(session_id):
                shadow_count += 1

        # Should be roughly 10% (with some tolerance)
        ratio = shadow_count / total
        assert 0.05 < ratio < 0.20  # 5-20% range for statistical variance

    @pytest.mark.asyncio
    async def test_should_route_no_active_test(self, tester):
        """Test routing returns False when no active test."""
        result = await tester.should_route_to_shadow(uuid4())
        assert result is False


@pytest.mark.unit
class TestShadowTesterEvaluation:
    """Test shadow test evaluation."""

    @pytest.mark.asyncio
    async def test_evaluate_shadow_test_deploy(self, tester, sample_adjustment):
        """Test evaluation recommends deploy when variant is better."""
        test = ShadowTest(
            adjustment_id=sample_adjustment.adjustment_id,
            control_metrics=ShadowTestMetrics(
                request_count=100,
                success_count=65,
                failure_count=35,
            ),
            variant_metrics=ShadowTestMetrics(
                request_count=100,
                success_count=85,
                failure_count=15,
            ),
            confidence=0.97,
        )

        decision = await tester.evaluate_shadow_test(test)
        assert decision == "deploy"

    @pytest.mark.asyncio
    async def test_evaluate_shadow_test_rollback(self, tester, sample_adjustment):
        """Test evaluation recommends rollback when variant is worse."""
        test = ShadowTest(
            adjustment_id=sample_adjustment.adjustment_id,
            control_metrics=ShadowTestMetrics(
                request_count=100,
                success_count=75,
                failure_count=25,
            ),
            variant_metrics=ShadowTestMetrics(
                request_count=100,
                success_count=55,
                failure_count=45,
            ),
            confidence=0.96,
        )

        decision = await tester.evaluate_shadow_test(test)
        assert decision == "rollback"

    @pytest.mark.asyncio
    async def test_evaluate_shadow_test_continue(self, tester, sample_adjustment):
        """Test evaluation recommends continue when confidence is low."""
        test = ShadowTest(
            adjustment_id=sample_adjustment.adjustment_id,
            control_metrics=ShadowTestMetrics(
                request_count=10,
                success_count=7,
                failure_count=3,
            ),
            variant_metrics=ShadowTestMetrics(
                request_count=10,
                success_count=8,
                failure_count=2,
            ),
            confidence=0.60,  # Below 95% threshold
        )

        decision = await tester.evaluate_shadow_test(test)
        assert decision == "continue"


@pytest.mark.unit
class TestShadowTesterMetrics:
    """Test shadow test metrics recording."""

    @pytest.mark.asyncio
    async def test_record_shadow_metrics_control(self, tester, sample_adjustment):
        """Test recording metrics for control group."""
        test = await tester.start_shadow_test(sample_adjustment)

        await tester.record_shadow_metrics(
            test_id=test.test_id,
            is_variant=False,
            success=True,
            latency_ms=150.0,
        )

        # Get updated test (would need storage in real implementation)
        # For now, just verify no errors

    @pytest.mark.asyncio
    async def test_record_shadow_metrics_variant(self, tester, sample_adjustment):
        """Test recording metrics for variant group."""
        test = await tester.start_shadow_test(sample_adjustment)

        await tester.record_shadow_metrics(
            test_id=test.test_id,
            is_variant=True,
            success=True,
            latency_ms=120.0,
        )


@pytest.mark.unit
class TestShadowTesterStatistics:
    """Test statistical confidence calculation."""

    @pytest.mark.asyncio
    async def test_confidence_calculation_significant(self, tester):
        """Test confidence calculation for significant difference."""
        # Large sample with clear difference should have high confidence
        test = ShadowTest(
            adjustment_id=uuid4(),
            control_metrics=ShadowTestMetrics(
                request_count=500,
                success_count=325,  # 65%
                failure_count=175,
            ),
            variant_metrics=ShadowTestMetrics(
                request_count=500,
                success_count=425,  # 85%
                failure_count=75,
            ),
        )

        # Calculate confidence (would use scipy.stats.ttest_ind)
        # For large difference with large samples, confidence should be high
        decision = await tester.evaluate_shadow_test(test)
        # With this difference, should recommend deploy
        assert decision in ["deploy", "continue"]

    @pytest.mark.asyncio
    async def test_confidence_calculation_not_significant(self, tester):
        """Test confidence calculation for insignificant difference."""
        # Small sample with small difference should have low confidence
        test = ShadowTest(
            adjustment_id=uuid4(),
            control_metrics=ShadowTestMetrics(
                request_count=20,
                success_count=14,  # 70%
                failure_count=6,
            ),
            variant_metrics=ShadowTestMetrics(
                request_count=20,
                success_count=15,  # 75%
                failure_count=5,
            ),
        )

        decision = await tester.evaluate_shadow_test(test)
        # Small sample, should continue collecting
        assert decision == "continue"
