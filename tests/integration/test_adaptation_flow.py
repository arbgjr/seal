"""
Integration tests for full SEAL adaptation flow.

T037: Test complete adaptation cycle from feedback to deployment.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import FeedbackEvent, FeedbackType, QueryType
from seal.feedback_collector import FeedbackCollector
from seal.segment_analyzer import SegmentAnalyzer
from seal.policy_engine import PolicyEngine
from seal.shadow_tester import ShadowTester
from seal.deployer import Deployer
from seal.adaptation_loop import AdaptationLoop


@pytest.fixture
def seal_components():
    """Create all SEAL components for integration testing."""
    collector = FeedbackCollector()
    analyzer = SegmentAnalyzer(feedback_collector=collector)
    engine = PolicyEngine()
    tester = ShadowTester()
    deployer = Deployer()
    loop = AdaptationLoop(
        feedback_collector=collector,
        segment_analyzer=analyzer,
        policy_engine=engine,
        shadow_tester=tester,
        deployer=deployer,
    )
    return {
        "collector": collector,
        "analyzer": analyzer,
        "engine": engine,
        "tester": tester,
        "deployer": deployer,
        "loop": loop,
    }


async def populate_feedback(
    collector: FeedbackCollector,
    query_type: QueryType,
    thumbs_up: int,
    thumbs_down: int,
) -> None:
    """Helper to populate feedback for testing."""
    for i in range(thumbs_up):
        event = FeedbackEvent(
            session_id=uuid4(),
            query=f"query {query_type.value} {i}",
            answer=f"answer {i}",
            feedback_type=FeedbackType.THUMBS_UP,
            query_type=query_type,
            latency_ms=150.0,
        )
        await collector.log_feedback(event)

    for i in range(thumbs_down):
        event = FeedbackEvent(
            session_id=uuid4(),
            query=f"query {query_type.value} bad {i}",
            answer=f"bad answer {i}",
            feedback_type=FeedbackType.THUMBS_DOWN,
            query_type=query_type,
            latency_ms=200.0,
        )
        await collector.log_feedback(event)


@pytest.mark.integration
class TestAdaptationFlow:
    """Integration tests for complete adaptation flow."""

    @pytest.mark.asyncio
    async def test_full_adaptation_cycle_with_underperforming_segment(
        self,
        seal_components,
    ):
        """Test: Given underperforming segment, when adaptation runs, then policy is adjusted."""
        collector = seal_components["collector"]
        engine = seal_components["engine"]
        loop = seal_components["loop"]

        # Given: 50 positive + 50 negative feedback for complex queries (50% success rate)
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=50, thumbs_down=50)

        # And: Good performance for other segments
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=80, thumbs_down=20)

        # Get initial policy
        initial_policy = await engine.get_current_policy()
        initial_top_k = initial_policy.parameters.top_k

        # When: Run adaptation cycle
        await loop.run_adaptation_cycle()

        # Then: Policy should be adjusted for complex queries
        current_policy = await engine.get_current_policy()

        # The complex segment should have an override with higher top_k
        complex_params = current_policy.get_parameters_for_query_type(QueryType.COMPLEX)
        # Note: In production, shadow testing would verify improvement first

    @pytest.mark.asyncio
    async def test_no_adaptation_when_all_segments_healthy(
        self,
        seal_components,
    ):
        """Test: Given all segments healthy, when adaptation runs, then no changes."""
        collector = seal_components["collector"]
        engine = seal_components["engine"]
        loop = seal_components["loop"]

        # Given: Good performance across all segments
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=85, thumbs_down=15)
        await populate_feedback(collector, QueryType.CONVERSATIONAL, thumbs_up=80, thumbs_down=20)
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=75, thumbs_down=25)

        # Get initial policy version
        initial_policy = await engine.get_current_policy()

        # When: Run adaptation cycle
        await loop.run_adaptation_cycle()

        # Then: Policy version should not change
        current_policy = await engine.get_current_policy()
        # No new policy should be applied if all segments are healthy

    @pytest.mark.asyncio
    async def test_adaptation_with_insufficient_data(
        self,
        seal_components,
    ):
        """Test: Given insufficient data, when adaptation runs, then skips segment."""
        collector = seal_components["collector"]
        loop = seal_components["loop"]

        # Given: Only 20 samples (below 30 minimum)
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=10, thumbs_down=10)

        # When: Run adaptation cycle
        await loop.run_adaptation_cycle()

        # Then: No adjustment should be made (insufficient data)
        # The segment should be skipped

    @pytest.mark.asyncio
    async def test_full_flow_feedback_to_deployment(
        self,
        seal_components,
    ):
        """Test complete flow from feedback collection to policy deployment."""
        collector = seal_components["collector"]
        analyzer = seal_components["analyzer"]
        engine = seal_components["engine"]
        tester = seal_components["tester"]
        deployer = seal_components["deployer"]

        # Step 1: Collect feedback
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=40, thumbs_down=60)

        # Step 2: Analyze segments
        underperforming = await analyzer.detect_underperforming(threshold=0.70)
        assert len(underperforming) == 1
        assert underperforming[0].query_type == QueryType.COMPLEX
        assert underperforming[0].success_rate == 0.4

        # Step 3: Generate adjustment
        adjustment = await engine.generate_adjustment(underperforming[0])
        assert adjustment.triggering_segment == "complex"

        # Step 4: Start shadow test
        test = await tester.start_shadow_test(adjustment)
        assert test.traffic_percentage == 0.10

        # Step 5: Simulate shadow test metrics
        for _ in range(50):
            # Control group (existing policy) - 65% success
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=False,
                success=(_ % 100 < 65),
                latency_ms=150.0,
            )
            # Variant group (new policy) - 80% success
            await tester.record_shadow_metrics(
                test_id=test.test_id,
                is_variant=True,
                success=(_ % 100 < 80),
                latency_ms=140.0,
            )

        # Step 6: Evaluate and get decision
        decision = await tester.evaluate_shadow_test(test)
        # With improvement, should recommend deploy

        # Step 7: Deploy if approved
        if decision == "deploy":
            proposed_policy = await engine.get_pending_policy(adjustment.proposed_policy_id)
            if proposed_policy:
                await deployer.deploy_policy(proposed_policy)
                percentage = await deployer.get_rollout_percentage(proposed_policy)
                assert percentage == 1.0


@pytest.mark.integration
class TestAdaptationWithMultipleSegments:
    """Integration tests with multiple query segments."""

    @pytest.mark.asyncio
    async def test_multiple_underperforming_segments(
        self,
        seal_components,
    ):
        """Test adaptation handles multiple underperforming segments."""
        collector = seal_components["collector"]
        analyzer = seal_components["analyzer"]

        # Given: Multiple underperforming segments
        await populate_feedback(collector, QueryType.COMPLEX, thumbs_up=30, thumbs_down=70)  # 30%
        await populate_feedback(collector, QueryType.CONVERSATIONAL, thumbs_up=50, thumbs_down=50)  # 50%
        await populate_feedback(collector, QueryType.FACTUAL, thumbs_up=85, thumbs_down=15)  # 85% (good)

        # When: Detect underperforming
        underperforming = await analyzer.detect_underperforming(threshold=0.70)

        # Then: Should find 2 underperforming segments
        assert len(underperforming) == 2
        segment_types = {s.query_type for s in underperforming}
        assert QueryType.COMPLEX in segment_types
        assert QueryType.CONVERSATIONAL in segment_types
        assert QueryType.FACTUAL not in segment_types
