"""
SEAL ShadowTester Service

Tests new policies on a subset of traffic before full deployment.
Uses statistical analysis to determine if changes are beneficial.

Sprint 23 - Deep-Thought Integration
FR-011: Test on configurable traffic percentage
FR-012: Compare for configurable duration
FR-013: Auto-rollback on regression
FR-014: Log with statistical confidence
"""

from datetime import datetime, timedelta
from uuid import UUID, uuid4
from typing import TYPE_CHECKING
import logging
import hashlib

from seal.models import (
    PolicyAdjustment,
    ShadowTest,
    ShadowDecision,
    ShadowTestMetrics,
)
from seal.protocols import StorageProtocol

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class ShadowTester:
    """Shadow testing service for SEAL.

    Tests new policies on a subset of traffic (default 10%) and uses
    statistical analysis to determine if the variant outperforms control.

    Usage:
        tester = ShadowTester(storage=your_storage)
        test = await tester.start_shadow_test(adjustment, traffic_pct=0.10)
        decision = await tester.evaluate_shadow_test(test)
    """

    def __init__(
        self,
        storage: StorageProtocol | None = None,
        confidence_threshold: float = 0.95,
    ):
        """Initialize ShadowTester.

        Args:
            storage: Optional storage backend. Uses in-memory storage if None.
            confidence_threshold: Required confidence for deploy/rollback decision.
        """
        self._storage = storage
        self._confidence_threshold = confidence_threshold
        self._active_test: ShadowTest | None = None
        self._test_history: list[ShadowTest] = []

    async def start_shadow_test(
        self,
        adjustment: PolicyAdjustment,
        traffic_pct: float = 0.10,
        duration_hours: int = 4,
    ) -> ShadowTest:
        """Start a shadow test for the given adjustment.

        Args:
            adjustment: The policy adjustment to test.
            traffic_pct: Percentage of traffic to route to variant (default: 10%).
            duration_hours: Duration of test in hours (default: 4).

        Returns:
            The created ShadowTest.
        """
        test = ShadowTest(
            adjustment_id=adjustment.adjustment_id,
            traffic_percentage=traffic_pct,
            duration_hours=duration_hours,
            control_metrics=ShadowTestMetrics(),
            variant_metrics=ShadowTestMetrics(),
        )

        self._active_test = test

        if self._storage:
            await self._storage.save_shadow_test(test)

        logger.info(
            "Shadow test started",
            extra={
                "test_id": str(test.test_id),
                "adjustment_id": str(adjustment.adjustment_id),
                "traffic_percentage": traffic_pct,
                "duration_hours": duration_hours,
            },
        )

        return test

    async def should_route_to_shadow(self, session_id: UUID) -> bool:
        """Determine if a request should be routed to shadow policy.

        Uses consistent hashing to ensure the same session always gets
        the same routing decision.

        Args:
            session_id: The session identifier.

        Returns:
            True if request should use shadow (variant) policy.
        """
        if not self._active_test:
            return False

        # Use consistent hashing for deterministic routing
        hash_input = f"{session_id}{self._active_test.test_id}".encode()
        hash_value = int(hashlib.sha256(hash_input).hexdigest(), 16)
        normalized = (hash_value % 10000) / 10000.0

        return normalized < self._active_test.traffic_percentage

    async def record_shadow_metrics(
        self,
        test_id: UUID,
        is_variant: bool,
        success: bool,
        latency_ms: float,
    ) -> None:
        """Record metrics for shadow test evaluation.

        Args:
            test_id: The test to record metrics for.
            is_variant: True if using variant (shadow) policy.
            success: True if the interaction was successful.
            latency_ms: Response latency in milliseconds.
        """
        if not self._active_test or self._active_test.test_id != test_id:
            logger.warning(f"No active test matching {test_id}")
            return

        metrics = (
            self._active_test.variant_metrics if is_variant
            else self._active_test.control_metrics
        )

        metrics.request_count += 1
        metrics.total_latency_ms += latency_ms

        if success:
            metrics.success_count += 1
        else:
            metrics.failure_count += 1

        # Update confidence periodically
        await self._update_confidence()

    async def _update_confidence(self) -> None:
        """Update statistical confidence based on collected metrics."""
        if not self._active_test:
            return

        control = self._active_test.control_metrics
        variant = self._active_test.variant_metrics

        # Need minimum samples for statistical test
        min_samples = 20
        if control.request_count < min_samples or variant.request_count < min_samples:
            self._active_test.confidence = 0.0
            return

        # Calculate confidence using two-proportion z-test approximation
        try:
            p1 = control.success_rate
            p2 = variant.success_rate
            n1 = control.request_count
            n2 = variant.request_count

            # Pooled proportion
            p_pool = (control.success_count + variant.success_count) / (n1 + n2)

            if p_pool == 0 or p_pool == 1:
                self._active_test.confidence = 0.0
                return

            # Standard error
            se = (p_pool * (1 - p_pool) * (1/n1 + 1/n2)) ** 0.5

            if se == 0:
                self._active_test.confidence = 0.0
                return

            # Z-score
            z = abs(p2 - p1) / se

            # Approximate confidence (using z-score)
            # For z >= 1.96, confidence >= 95%
            if z >= 2.58:
                self._active_test.confidence = 0.99
            elif z >= 1.96:
                self._active_test.confidence = 0.95
            elif z >= 1.645:
                self._active_test.confidence = 0.90
            else:
                self._active_test.confidence = min(z / 1.96 * 0.95, 0.89)

        except (ZeroDivisionError, ValueError):
            self._active_test.confidence = 0.0

    async def evaluate_shadow_test(
        self,
        test: ShadowTest,
    ) -> str:
        """Evaluate shadow test results and make a decision.

        Args:
            test: The shadow test to evaluate.

        Returns:
            Decision string: "deploy", "rollback", or "continue".
        """
        # Check if test has enough data
        min_samples = 20
        if (test.control_metrics.request_count < min_samples or
            test.variant_metrics.request_count < min_samples):
            logger.info(
                "Shadow test continuing: insufficient samples",
                extra={
                    "test_id": str(test.test_id),
                    "control_samples": test.control_metrics.request_count,
                    "variant_samples": test.variant_metrics.request_count,
                },
            )
            return "continue"

        # Check statistical significance
        if test.confidence < self._confidence_threshold:
            logger.info(
                "Shadow test continuing: insufficient confidence",
                extra={
                    "test_id": str(test.test_id),
                    "confidence": test.confidence,
                    "threshold": self._confidence_threshold,
                },
            )
            return "continue"

        # Make decision based on improvement
        improvement = test.improvement

        if improvement > 0:
            decision = "deploy"
            logger.info(
                "Shadow test recommends deployment",
                extra={
                    "test_id": str(test.test_id),
                    "improvement": improvement,
                    "control_rate": test.control_metrics.success_rate,
                    "variant_rate": test.variant_metrics.success_rate,
                },
            )
        else:
            decision = "rollback"
            logger.warning(
                "Shadow test recommends rollback",
                extra={
                    "test_id": str(test.test_id),
                    "regression": -improvement,
                    "control_rate": test.control_metrics.success_rate,
                    "variant_rate": test.variant_metrics.success_rate,
                },
            )

        # Finalize test
        test.decision = ShadowDecision(decision)
        test.end_time = datetime.utcnow()

        if self._storage:
            await self._storage.save_shadow_test(test)

        self._test_history.append(test)
        self._active_test = None

        return decision

    async def get_active_test(self) -> ShadowTest | None:
        """Get currently running shadow test, if any.

        Returns:
            The active ShadowTest or None.
        """
        if self._storage:
            return await self._storage.get_active_shadow_test()
        return self._active_test

    async def cancel_shadow_test(self, test_id: UUID, reason: str) -> None:
        """Cancel an active shadow test.

        Args:
            test_id: The test to cancel.
            reason: Reason for cancellation.
        """
        if self._active_test and self._active_test.test_id == test_id:
            self._active_test.decision = ShadowDecision.ROLLBACK
            self._active_test.end_time = datetime.utcnow()
            self._test_history.append(self._active_test)
            self._active_test = None

            logger.info(
                "Shadow test cancelled",
                extra={
                    "test_id": str(test_id),
                    "reason": reason,
                },
            )
