"""
SEAL Protocols

Protocol definitions for dependency injection and framework-agnostic design.
All services implement these protocols for loose coupling.

Sprint 23 - Deep-Thought Integration
Pattern: Protocol-based dependency injection (MULTI_REPO_STANDARD.md)
"""

from typing import Protocol, runtime_checkable
from datetime import datetime
from uuid import UUID

# Forward references for type hints
from seal.models import (
    FeedbackEvent,
    QuerySegment,
    Policy,
    PolicyAdjustment,
    ShadowTest,
)


@runtime_checkable
class StorageProtocol(Protocol):
    """Protocol for storage backend abstraction.

    Implementations: PostgreSQL, SQLite (testing), In-memory (testing only)
    """

    async def save_feedback(self, event: FeedbackEvent) -> None:
        """Save a feedback event to storage."""
        ...

    async def get_feedback(
        self,
        window_start: datetime,
        window_end: datetime,
        query_type: str | None = None,
    ) -> list[FeedbackEvent]:
        """Retrieve feedback events within a time window."""
        ...

    async def save_policy(self, policy: Policy) -> None:
        """Save a policy to storage."""
        ...

    async def get_current_policy(self, query_type: str | None = None) -> Policy | None:
        """Get the currently active policy."""
        ...

    async def get_policy_history(self, limit: int = 100) -> list[Policy]:
        """Get policy change history for audit trail."""
        ...

    async def save_shadow_test(self, test: ShadowTest) -> None:
        """Save shadow test results."""
        ...

    async def get_active_shadow_test(self) -> ShadowTest | None:
        """Get currently running shadow test, if any."""
        ...


@runtime_checkable
class FeedbackCollectorProtocol(Protocol):
    """Protocol for feedback collection service.

    Captures both explicit (thumbs up/down) and implicit (reformulation) signals.
    All operations must be async and non-blocking (<50ms).
    """

    async def log_feedback(self, event: FeedbackEvent) -> None:
        """Log a feedback event asynchronously.

        Must complete in <50ms to avoid impacting response time.
        """
        ...

    async def get_feedback(self, window_hours: int = 24) -> list[FeedbackEvent]:
        """Get feedback events from the specified time window."""
        ...

    async def get_feedback_by_type(
        self,
        query_type: str,
        window_hours: int = 24,
    ) -> list[FeedbackEvent]:
        """Get feedback events filtered by query type."""
        ...


@runtime_checkable
class SegmentAnalyzerProtocol(Protocol):
    """Protocol for query segment analysis service.

    Aggregates feedback by query type and detects underperforming segments.
    """

    async def analyze_segments(self, window_hours: int = 24) -> list[QuerySegment]:
        """Analyze all query segments within the time window."""
        ...

    async def detect_underperforming(
        self,
        threshold: float = 0.70,
        min_samples: int = 30,
    ) -> list[QuerySegment]:
        """Detect segments with success rate below threshold.

        Requires minimum samples for statistical significance.
        """
        ...


@runtime_checkable
class PolicyEngineProtocol(Protocol):
    """Protocol for policy management service.

    Generates and manages policy adjustments based on segment analysis.
    """

    async def get_current_policy(self, query_type: str | None = None) -> Policy:
        """Get the current active policy, optionally filtered by query type."""
        ...

    async def generate_adjustment(
        self,
        segment: QuerySegment,
    ) -> PolicyAdjustment:
        """Generate a policy adjustment for an underperforming segment."""
        ...

    async def apply_policy(self, policy: Policy) -> None:
        """Apply a policy, making it active."""
        ...

    async def get_policy_history(self, limit: int = 100) -> list[Policy]:
        """Get policy history for oscillation detection and audit."""
        ...


@runtime_checkable
class ShadowTesterProtocol(Protocol):
    """Protocol for shadow testing service.

    Tests new policies on a subset of traffic before full deployment.
    """

    async def start_shadow_test(
        self,
        adjustment: PolicyAdjustment,
        traffic_pct: float = 0.10,
        duration_hours: int = 4,
    ) -> ShadowTest:
        """Start a shadow test for the given adjustment."""
        ...

    async def evaluate_shadow_test(
        self,
        test: ShadowTest,
    ) -> str:  # Returns "deploy", "rollback", or "continue"
        """Evaluate shadow test results and make a decision."""
        ...

    async def should_route_to_shadow(self, session_id: UUID) -> bool:
        """Determine if a request should be routed to shadow policy."""
        ...

    async def record_shadow_metrics(
        self,
        test_id: UUID,
        is_variant: bool,
        success: bool,
        latency_ms: float,
    ) -> None:
        """Record metrics for shadow test evaluation."""
        ...


@runtime_checkable
class DeployerProtocol(Protocol):
    """Protocol for gradual deployment service.

    Manages staged rollout of new policies with monitoring.
    """

    async def deploy_policy(
        self,
        policy: Policy,
        stages: list[float] | None = None,
    ) -> None:
        """Deploy a policy through gradual rollout stages.

        Default stages: [0.10, 0.50, 1.0]
        """
        ...

    async def monitor_deployment(self, policy: Policy) -> bool:
        """Monitor deployment and return True if healthy."""
        ...

    async def rollback_policy(self, policy: Policy, reason: str) -> None:
        """Rollback a deployed policy."""
        ...

    async def get_rollout_percentage(self, policy: Policy) -> float:
        """Get current rollout percentage for a policy."""
        ...


@runtime_checkable
class AdaptationLoopProtocol(Protocol):
    """Protocol for the main adaptation orchestrator.

    Coordinates the full adaptation cycle:
    collect -> analyze -> adjust -> shadow -> deploy
    """

    async def run_adaptation_cycle(self) -> None:
        """Run a single adaptation cycle."""
        ...

    async def schedule_adaptation(self, interval_hours: int = 1) -> None:
        """Schedule recurring adaptation cycles."""
        ...

    async def detect_oscillation(self, policy_history: list[Policy]) -> bool:
        """Detect if policies are oscillating between values."""
        ...

    async def trigger_human_review(self, reason: str) -> None:
        """Trigger human review when automatic adaptation cannot proceed."""
        ...
