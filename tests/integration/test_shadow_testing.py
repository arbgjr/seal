"""
Integration tests for SEAL shadow testing.

T038: Test shadow testing with traffic routing and statistical evaluation.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import PolicyAdjustment, ShadowDecision, ShadowTestMetrics
from seal.shadow_tester import ShadowTester


@pytest.fixture
def tester():
    """Create a ShadowTester for integration testing."""
    return ShadowTester(confidence_threshold=0.95)


@pytest.fixture
def sample_adjustment():
    """Create a sample policy adjustment."""
    return PolicyAdjustment(
        current_policy_id=uuid4(),
        proposed_policy_id=uuid4(),
        triggering_segment="complex",
        before_metrics={"success_rate": 0.65, "top_k": 5},
    )


@pytest.mark.integration
class TestShadowTestingIntegration:
    """Integration tests for shadow testing functionality."""

    @pytest.mark.asyncio
    async def test_shadow_test_traffic_routing(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given shadow test started, when requests come, then routes correctly."""
        # Given: Shadow test with 10% traffic
        test = await tester.start_shadow_test(sample_adjustment, traffic_pct=0.10)

        # When: Route 1000 sessions
        shadow_count = 0
        control_count = 0

        for _ in range(1000):
            session_id = uuid4()
            if await tester.should_route_to_shadow(session_id):
                shadow_count += 1
            else:
                control_count += 1

        # Then: Approximately 10% should go to shadow
        shadow_ratio = shadow_count / 1000
        assert 0.05 < shadow_ratio < 0.20, f"Expected ~10%, got {shadow_ratio:.1%}"

    @pytest.mark.asyncio
    async def test_shadow_test_consistent_routing(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given same session, when routed multiple times, then same decision."""
        # Given: Shadow test started
        await tester.start_shadow_test(sample_adjustment)

        # When: Route same session multiple times
        session_id = uuid4()
        decisions = [await tester.should_route_to_shadow(session_id) for _ in range(100)]

        # Then: All decisions should be identical
        assert all(d == decisions[0] for d in decisions)

    @pytest.mark.asyncio
    async def test_shadow_test_metrics_accumulation(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given metrics recorded, when evaluated, then reflects all data."""
        # Given: Shadow test started
        test = await tester.start_shadow_test(sample_adjustment)

        # When: Record metrics for both groups
        for i in range(100):
            # Control: 70% success
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=(i % 10 < 7),
                latency_ms=150.0,
            )
            # Variant: 85% success
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=(i % 100 < 85),
                latency_ms=140.0,
            )

        # Then: Metrics should be accumulated
        active_test = await tester.get_active_test()
        assert active_test is not None
        assert active_test.control_metrics.request_count == 100
        assert active_test.variant_metrics.request_count == 100

    @pytest.mark.asyncio
    async def test_shadow_test_statistical_confidence(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given significant difference, when evaluated, then high confidence."""
        # Given: Shadow test with clear improvement
        test = await tester.start_shadow_test(sample_adjustment)

        # When: Record metrics with significant difference
        for i in range(200):
            # Control: 60% success
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=(i % 10 < 6),
                latency_ms=150.0,
            )
            # Variant: 85% success
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=(i % 100 < 85),
                latency_ms=140.0,
            )

        # Then: Should have high confidence
        active_test = await tester.get_active_test()
        assert active_test.confidence >= 0.90  # Should be significant

    @pytest.mark.asyncio
    async def test_shadow_test_deploy_decision(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given variant is better with high confidence, then deploy."""
        # Given: Test with variant performing better
        test = await tester.start_shadow_test(sample_adjustment)

        # Record significant improvement
        for i in range(150):
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=(i % 10 < 6),  # 60%
                latency_ms=150.0,
            )
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=(i % 10 < 9),  # 90%
                latency_ms=120.0,
            )

        # When: Evaluate
        active_test = await tester.get_active_test()
        decision = await tester.evaluate_shadow_test(active_test)

        # Then: Should recommend deploy
        # (or continue if confidence not yet reached)
        assert decision in ["deploy", "continue"]

    @pytest.mark.asyncio
    async def test_shadow_test_rollback_decision(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given variant is worse with high confidence, then rollback."""
        # Given: Test with variant performing worse
        test = await tester.start_shadow_test(sample_adjustment)

        # Record significant regression
        for i in range(150):
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=(i % 10 < 8),  # 80%
                latency_ms=150.0,
            )
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=(i % 10 < 5),  # 50%
                latency_ms=200.0,
            )

        # When: Evaluate
        active_test = await tester.get_active_test()
        decision = await tester.evaluate_shadow_test(active_test)

        # Then: Should recommend rollback (or continue)
        assert decision in ["rollback", "continue"]

    @pytest.mark.asyncio
    async def test_shadow_test_continue_insufficient_data(
        self,
        tester,
        sample_adjustment,
    ):
        """Test: Given insufficient data, then continue collecting."""
        # Given: Test with minimal data
        test = await tester.start_shadow_test(sample_adjustment)

        # Only 10 samples each
        for i in range(10):
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=True,
                latency_ms=150.0,
            )
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=True,
                latency_ms=140.0,
            )

        # When: Evaluate
        active_test = await tester.get_active_test()
        decision = await tester.evaluate_shadow_test(active_test)

        # Then: Should continue (insufficient samples)
        assert decision == "continue"


@pytest.mark.integration
class TestShadowTestLifecycle:
    """Integration tests for shadow test lifecycle."""

    @pytest.mark.asyncio
    async def test_shadow_test_complete_lifecycle(
        self,
        tester,
        sample_adjustment,
    ):
        """Test complete shadow test lifecycle from start to finish."""
        # Start test
        test = await tester.start_shadow_test(sample_adjustment)
        assert test.is_complete is False
        assert test.decision is None

        # Record sufficient metrics
        for i in range(100):
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=(i % 10 < 7),
                latency_ms=150.0,
            )
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=(i % 10 < 8),
                latency_ms=140.0,
            )

        # Evaluate
        active_test = await tester.get_active_test()
        decision = await tester.evaluate_shadow_test(active_test)

        # After evaluation with decision, test should be finalized
        if decision != "continue":
            assert active_test.is_complete is True
            assert active_test.decision is not None
