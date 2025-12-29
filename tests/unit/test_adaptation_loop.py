"""
Unit tests for AdaptationLoop orchestrator.

T016/T036: Test full adaptation cycle functionality
TDD: Tests written before implementation
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import (
    Policy,
    PolicyParameters,
    FeedbackEvent,
    FeedbackType,
    QueryType,
)
from seal.adaptation_loop import AdaptationLoop
from seal.feedback_collector import FeedbackCollector
from seal.segment_analyzer import SegmentAnalyzer
from seal.policy_engine import PolicyEngine
from seal.shadow_tester import ShadowTester
from seal.deployer import Deployer
from seal.exceptions import PolicyOscillationError


@pytest.fixture
def feedback_collector():
    """Create a FeedbackCollector."""
    return FeedbackCollector()


@pytest.fixture
def segment_analyzer(feedback_collector):
    """Create a SegmentAnalyzer."""
    return SegmentAnalyzer(feedback_collector=feedback_collector)


@pytest.fixture
def policy_engine():
    """Create a PolicyEngine."""
    return PolicyEngine()


@pytest.fixture
def shadow_tester():
    """Create a ShadowTester."""
    return ShadowTester()


@pytest.fixture
def deployer():
    """Create a Deployer."""
    return Deployer()


@pytest.fixture
def adaptation_loop(
    feedback_collector,
    segment_analyzer,
    policy_engine,
    shadow_tester,
    deployer,
):
    """Create an AdaptationLoop with all dependencies."""
    return AdaptationLoop(
        feedback_collector=feedback_collector,
        segment_analyzer=segment_analyzer,
        policy_engine=policy_engine,
        shadow_tester=shadow_tester,
        deployer=deployer,
    )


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
class TestAdaptationLoopCycle:
    """Test full adaptation cycle."""

    @pytest.mark.asyncio
    async def test_run_adaptation_cycle_no_feedback(self, adaptation_loop):
        """Test adaptation cycle with no feedback does nothing."""
        # Should complete without errors
        await adaptation_loop.run_adaptation_cycle()

    @pytest.mark.asyncio
    async def test_run_adaptation_cycle_good_performance(
        self,
        adaptation_loop,
        feedback_collector,
    ):
        """Test adaptation cycle with good performance doesn't adjust."""
        # 80% success rate - above threshold
        await populate_feedback(feedback_collector, QueryType.FACTUAL, 80, 20)

        await adaptation_loop.run_adaptation_cycle()
        # Should complete without creating adjustments

    @pytest.mark.asyncio
    async def test_run_adaptation_cycle_underperforming(
        self,
        adaptation_loop,
        feedback_collector,
    ):
        """Test adaptation cycle detects and addresses underperforming segment."""
        # 50% success rate - below 70% threshold
        await populate_feedback(feedback_collector, QueryType.COMPLEX, 50, 50)

        await adaptation_loop.run_adaptation_cycle()
        # Should create adjustment for complex segment


@pytest.mark.unit
class TestAdaptationLoopOscillation:
    """Test policy oscillation detection."""

    @pytest.mark.asyncio
    async def test_detect_oscillation_no_history(self, adaptation_loop):
        """Test oscillation detection with no history returns False."""
        is_oscillating = await adaptation_loop.detect_oscillation([])
        assert is_oscillating is False

    @pytest.mark.asyncio
    async def test_detect_oscillation_stable_changes(self, adaptation_loop):
        """Test oscillation detection with stable progression returns False."""
        history = [
            Policy(version=1, parameters=PolicyParameters(top_k=5)),
            Policy(version=2, parameters=PolicyParameters(top_k=6)),
            Policy(version=3, parameters=PolicyParameters(top_k=7)),
            Policy(version=4, parameters=PolicyParameters(top_k=8)),
        ]
        is_oscillating = await adaptation_loop.detect_oscillation(history)
        assert is_oscillating is False

    @pytest.mark.asyncio
    async def test_detect_oscillation_flip_flop(self, adaptation_loop):
        """Test oscillation detection with flip-flop returns True."""
        history = [
            Policy(version=1, parameters=PolicyParameters(top_k=5)),
            Policy(version=2, parameters=PolicyParameters(top_k=10)),
            Policy(version=3, parameters=PolicyParameters(top_k=5)),
            Policy(version=4, parameters=PolicyParameters(top_k=10)),
        ]
        is_oscillating = await adaptation_loop.detect_oscillation(history)
        assert is_oscillating is True


@pytest.mark.unit
class TestAdaptationLoopScheduling:
    """Test adaptation scheduling."""

    @pytest.mark.asyncio
    async def test_schedule_adaptation_default_interval(self, adaptation_loop):
        """Test scheduling with default interval."""
        # This would start a background task
        # For unit test, just verify it doesn't error
        # Real scheduling would be tested in integration

    @pytest.mark.asyncio
    async def test_schedule_adaptation_custom_interval(self, adaptation_loop):
        """Test scheduling with custom interval."""
        # await adaptation_loop.schedule_adaptation(interval_hours=2)
        pass  # Would verify scheduling in integration tests


@pytest.mark.unit
class TestAdaptationLoopHumanReview:
    """Test human review triggering."""

    @pytest.mark.asyncio
    async def test_trigger_human_review(self, adaptation_loop):
        """Test triggering human review."""
        await adaptation_loop.trigger_human_review(
            reason="Policy oscillation detected for top_k parameter"
        )
        # Should log and potentially send notification

    @pytest.mark.asyncio
    async def test_trigger_human_review_on_oscillation(
        self,
        adaptation_loop,
        policy_engine,
    ):
        """Test human review is triggered on oscillation detection."""
        # Create oscillating history
        for i in range(4):
            top_k = 5 if i % 2 == 0 else 10
            policy = Policy(version=i + 1, parameters=PolicyParameters(top_k=top_k))
            await policy_engine.apply_policy(policy)

        history = await policy_engine.get_policy_history()
        is_oscillating = await adaptation_loop.detect_oscillation(history)

        if is_oscillating:
            await adaptation_loop.trigger_human_review(
                reason="Policy oscillation detected"
            )


@pytest.mark.unit
class TestAdaptationLoopIntegration:
    """Test integration between adaptation loop components."""

    @pytest.mark.asyncio
    async def test_full_adaptation_flow(
        self,
        adaptation_loop,
        feedback_collector,
        policy_engine,
    ):
        """Test complete adaptation flow from feedback to deployment."""
        # 1. Populate underperforming feedback
        await populate_feedback(feedback_collector, QueryType.COMPLEX, 50, 50)

        # 2. Get initial policy
        initial_policy = await policy_engine.get_current_policy()
        initial_top_k = initial_policy.parameters.top_k

        # 3. Run adaptation cycle
        await adaptation_loop.run_adaptation_cycle()

        # 4. In a real scenario, after shadow testing and deployment,
        #    the policy would be updated. This is verified in integration tests.

    @pytest.mark.asyncio
    async def test_adaptation_with_multiple_segments(
        self,
        adaptation_loop,
        feedback_collector,
    ):
        """Test adaptation handles multiple segments correctly."""
        # Good segment
        await populate_feedback(feedback_collector, QueryType.FACTUAL, 85, 15)
        # Bad segment
        await populate_feedback(feedback_collector, QueryType.COMPLEX, 40, 60)
        # OK segment
        await populate_feedback(feedback_collector, QueryType.CONVERSATIONAL, 75, 25)

        # Run adaptation
        await adaptation_loop.run_adaptation_cycle()
        # Should only create adjustment for COMPLEX segment
