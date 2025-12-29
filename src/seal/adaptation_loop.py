"""
SEAL AdaptationLoop Service

Main orchestrator for the continuous adaptation cycle.
Coordinates feedback collection, analysis, policy adjustment, testing, and deployment.

Sprint 23 - Deep-Thought Integration
This is the core orchestrator that ties all SEAL components together.

Adaptation Cycle:
1. Collect feedback from FeedbackCollector
2. Analyze segments with SegmentAnalyzer
3. Generate adjustments with PolicyEngine
4. Test with ShadowTester
5. Deploy with Deployer
"""

from datetime import datetime, timedelta
from typing import TYPE_CHECKING
import logging
import asyncio

from seal.models import (
    Policy,
    PolicyParameters,
    PolicyAdjustment,
    AdjustmentStatus,
    QuerySegment,
    QueryType,
)
from seal.protocols import (
    FeedbackCollectorProtocol,
    SegmentAnalyzerProtocol,
    PolicyEngineProtocol,
    ShadowTesterProtocol,
    DeployerProtocol,
)
from seal.exceptions import PolicyOscillationError, AdaptationError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class AdaptationLoop:
    """Main adaptation orchestrator for SEAL.

    Coordinates the full adaptation cycle:
    collect -> analyze -> adjust -> shadow test -> deploy

    Usage:
        loop = AdaptationLoop(
            feedback_collector=collector,
            segment_analyzer=analyzer,
            policy_engine=engine,
            shadow_tester=tester,
            deployer=deployer,
        )
        await loop.run_adaptation_cycle()
    """

    def __init__(
        self,
        feedback_collector: FeedbackCollectorProtocol,
        segment_analyzer: SegmentAnalyzerProtocol,
        policy_engine: PolicyEngineProtocol,
        shadow_tester: ShadowTesterProtocol,
        deployer: DeployerProtocol,
        success_threshold: float = 0.70,
        min_samples: int = 30,
        oscillation_window: int = 6,
    ):
        """Initialize AdaptationLoop.

        Args:
            feedback_collector: Service for collecting feedback.
            segment_analyzer: Service for analyzing query segments.
            policy_engine: Service for managing policies.
            shadow_tester: Service for shadow testing.
            deployer: Service for gradual deployment.
            success_threshold: Threshold for underperforming detection (default: 70%).
            min_samples: Minimum samples for statistical significance.
            oscillation_window: Number of policies to check for oscillation.
        """
        self._collector = feedback_collector
        self._analyzer = segment_analyzer
        self._engine = policy_engine
        self._tester = shadow_tester
        self._deployer = deployer
        self._success_threshold = success_threshold
        self._min_samples = min_samples
        self._oscillation_window = oscillation_window
        self._is_running = False
        self._human_review_required = False

    async def run_adaptation_cycle(self) -> None:
        """Run a single adaptation cycle.

        Steps:
        1. Analyze segments for underperformance
        2. Check for policy oscillation
        3. Generate adjustments for underperforming segments
        4. Run shadow tests
        5. Deploy successful policies
        """
        logger.info("Starting adaptation cycle")

        try:
            # Step 1: Analyze segments
            underperforming = await self._analyzer.detect_underperforming(
                threshold=self._success_threshold,
                min_samples=self._min_samples,
            )

            if not underperforming:
                logger.info("No underperforming segments detected")
                return

            logger.info(
                f"Found {len(underperforming)} underperforming segments",
                extra={
                    "segments": [s.query_type.value for s in underperforming],
                },
            )

            # Step 2: Check for oscillation
            history = await self._engine.get_policy_history(
                limit=self._oscillation_window
            )
            if await self.detect_oscillation(history):
                await self.trigger_human_review(
                    reason="Policy oscillation detected - automatic adaptation paused"
                )
                return

            # Step 3: Process each underperforming segment
            for segment in underperforming:
                await self._process_segment(segment)

        except Exception as e:
            logger.error(
                f"Adaptation cycle failed: {e}",
                exc_info=True,
            )
            raise AdaptationError(phase="adaptation_cycle", reason=str(e))

        logger.info("Adaptation cycle complete")

    async def _process_segment(self, segment: QuerySegment) -> None:
        """Process a single underperforming segment.

        Args:
            segment: The underperforming segment to process.
        """
        logger.info(
            f"Processing segment: {segment.query_type.value}",
            extra={
                "success_rate": segment.success_rate,
                "sample_count": segment.total_count,
            },
        )

        try:
            # Generate adjustment
            adjustment = await self._engine.generate_adjustment(segment)

            # Start shadow test
            test = await self._tester.start_shadow_test(
                adjustment,
                traffic_pct=0.10,
                duration_hours=4,
            )

            # In production, we'd wait for the test to complete
            # For now, simulate immediate evaluation
            decision = await self._tester.evaluate_shadow_test(test)

            if decision == "deploy":
                # Get proposed policy and deploy
                proposed_policy = await self._engine.get_pending_policy(
                    adjustment.proposed_policy_id
                )
                if proposed_policy:
                    await self._deployer.deploy_policy(proposed_policy)
                    await self._engine.apply_policy(proposed_policy)

                    # Finalize adjustment
                    await self._engine.finalize_adjustment(
                        adjustment,
                        after_metrics={
                            "success_rate": test.variant_metrics.success_rate,
                            "improvement": test.improvement,
                        },
                        status=AdjustmentStatus.DEPLOYED,
                    )

            elif decision == "rollback":
                # Finalize as rolled back
                await self._engine.finalize_adjustment(
                    adjustment,
                    after_metrics={
                        "success_rate": test.variant_metrics.success_rate,
                        "regression": -test.improvement,
                    },
                    status=AdjustmentStatus.ROLLED_BACK,
                )

            # "continue" means test needs more data - handle in production

        except Exception as e:
            logger.error(
                f"Failed to process segment {segment.query_type.value}: {e}",
                exc_info=True,
            )

    async def schedule_adaptation(self, interval_hours: int = 1) -> None:
        """Schedule recurring adaptation cycles.

        Args:
            interval_hours: Hours between adaptation cycles.
        """
        self._is_running = True
        logger.info(f"Scheduling adaptation every {interval_hours} hours")

        while self._is_running:
            await self.run_adaptation_cycle()
            await asyncio.sleep(interval_hours * 3600)

    async def stop_adaptation(self) -> None:
        """Stop scheduled adaptation cycles."""
        self._is_running = False
        logger.info("Adaptation scheduling stopped")

    async def detect_oscillation(self, policy_history: list[Policy]) -> bool:
        """Detect if policies are oscillating between values.

        Checks if key parameters flip-flop between values over recent history.

        Args:
            policy_history: Recent policy history (newest first).

        Returns:
            True if oscillation is detected.
        """
        if len(policy_history) < 4:
            return False

        # Check top_k parameter for oscillation pattern
        top_k_values = [p.parameters.top_k for p in policy_history[:6]]

        if len(top_k_values) >= 4:
            # Check for A-B-A-B pattern
            for i in range(len(top_k_values) - 3):
                if (top_k_values[i] == top_k_values[i + 2] and
                    top_k_values[i + 1] == top_k_values[i + 3] and
                    top_k_values[i] != top_k_values[i + 1]):
                    logger.warning(
                        "Oscillation detected in top_k parameter",
                        extra={
                            "values": top_k_values[:6],
                            "pattern": f"{top_k_values[i]}-{top_k_values[i+1]}-{top_k_values[i+2]}-{top_k_values[i+3]}",
                        },
                    )
                    return True

        return False

    async def trigger_human_review(self, reason: str) -> None:
        """Trigger human review when automatic adaptation cannot proceed.

        Args:
            reason: Reason for requiring human review.
        """
        self._human_review_required = True

        logger.warning(
            "Human review triggered",
            extra={"reason": reason},
        )

        # In production, this would:
        # - Send notification (email, Slack, etc.)
        # - Create a ticket in issue tracking system
        # - Pause automatic adaptation
        # For now, just log and set flag

    @property
    def human_review_required(self) -> bool:
        """Check if human review is required."""
        return self._human_review_required

    async def clear_human_review(self) -> None:
        """Clear human review flag after review is complete."""
        self._human_review_required = False
        logger.info("Human review cleared - adaptation resumed")

    async def get_adaptation_status(self) -> dict:
        """Get current adaptation status.

        Returns:
            Dictionary with adaptation status information.
        """
        current_policy = await self._engine.get_current_policy()
        active_test = await self._tester.get_active_test()

        return {
            "is_running": self._is_running,
            "human_review_required": self._human_review_required,
            "current_policy_version": current_policy.version,
            "current_policy_id": str(current_policy.policy_id),
            "active_shadow_test": str(active_test.test_id) if active_test else None,
            "success_threshold": self._success_threshold,
            "min_samples": self._min_samples,
        }
