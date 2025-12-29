"""
SEAL PolicyEngine Service

Manages policies and generates adjustments based on segment analysis.
Supports versioning, query type overrides, and audit trail.

Sprint 23 - Deep-Thought Integration
FR-007: Generate policy adjustments based on failure patterns
FR-008: Support adjustment of retrieval parameters
FR-009: Support adjustment of agent decision parameters
FR-010: Version all policies with timestamps and metrics
"""

from datetime import datetime
from uuid import UUID, uuid4
from typing import TYPE_CHECKING
import logging

from seal.models import (
    Policy,
    PolicyParameters,
    PolicyAdjustment,
    AdjustmentStatus,
    QuerySegment,
    QueryType,
)
from seal.protocols import StorageProtocol

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class PolicyEngine:
    """Policy management engine for SEAL.

    Manages policy lifecycle: creation, adjustment, versioning, and audit trail.

    Usage:
        engine = PolicyEngine(storage=your_storage)
        current = await engine.get_current_policy()
        adjustment = await engine.generate_adjustment(underperforming_segment)
        await engine.apply_policy(new_policy)
    """

    # Default policy configuration
    DEFAULT_POLICY = Policy(
        version=1,
        parameters=PolicyParameters(
            top_k=5,
            similarity_threshold=0.7,
            reranking_enabled=True,
            debate_trigger_threshold=0.3,
            skip_retrieval_threshold=0.9,
            temperature=0.7,
            max_tokens=2048,
        ),
        is_active=True,
        created_by="default",
    )

    def __init__(self, storage: StorageProtocol | None = None):
        """Initialize PolicyEngine.

        Args:
            storage: Optional storage backend. Uses in-memory storage if None.
        """
        self._storage = storage
        self._current_policy: Policy | None = None
        self._policy_history: list[Policy] = []
        self._pending_policies: dict[UUID, Policy] = {}

    async def get_current_policy(self, query_type: str | None = None) -> Policy:
        """Get the current active policy.

        Args:
            query_type: Optional query type for getting type-specific parameters.

        Returns:
            The current active Policy.
        """
        if self._storage:
            policy = await self._storage.get_current_policy(query_type)
            if policy:
                return policy

        if self._current_policy:
            return self._current_policy

        # Return default policy if none exists
        return self.DEFAULT_POLICY

    async def generate_adjustment(
        self,
        segment: QuerySegment,
    ) -> PolicyAdjustment:
        """Generate a policy adjustment for an underperforming segment.

        Analyzes the segment metrics and proposes parameter changes
        to improve performance.

        Args:
            segment: The underperforming QuerySegment.

        Returns:
            A proposed PolicyAdjustment.
        """
        current = await self.get_current_policy()
        current_params = current.get_parameters_for_query_type(segment.query_type)

        # Generate proposed parameters based on segment issues
        proposed_params = self._calculate_adjustment(segment, current_params)

        # Create new policy version
        proposed_policy = Policy(
            version=current.version + 1,
            parameters=current.parameters.model_copy(),
            query_type_overrides={
                **current.query_type_overrides,
                segment.query_type.value: proposed_params,
            },
            created_by="seal_adaptation",
        )

        # Store pending policy
        self._pending_policies[proposed_policy.policy_id] = proposed_policy

        # Create adjustment record
        adjustment = PolicyAdjustment(
            current_policy_id=current.policy_id,
            proposed_policy_id=proposed_policy.policy_id,
            triggering_segment=segment.query_type.value,
            before_metrics={
                "success_rate": segment.success_rate,
                "top_k": current_params.top_k,
                "similarity_threshold": current_params.similarity_threshold,
                "reranking_enabled": current_params.reranking_enabled,
                "avg_latency_ms": segment.avg_latency_ms,
            },
            reason=self._generate_reason(segment, current_params, proposed_params),
        )

        logger.info(
            "Policy adjustment generated",
            extra={
                "adjustment_id": str(adjustment.adjustment_id),
                "segment": segment.query_type.value,
                "success_rate": segment.success_rate,
                "current_top_k": current_params.top_k,
                "proposed_top_k": proposed_params.top_k,
            },
        )

        return adjustment

    def _calculate_adjustment(
        self,
        segment: QuerySegment,
        current_params: PolicyParameters,
    ) -> PolicyParameters:
        """Calculate proposed parameter adjustments.

        Uses heuristics based on segment performance to propose changes.

        Args:
            segment: The underperforming segment.
            current_params: Current policy parameters.

        Returns:
            Proposed PolicyParameters.
        """
        new_params = current_params.model_copy()

        # Heuristic 1: Low success rate -> increase top_k
        if segment.success_rate < 0.6:
            new_params.top_k = min(current_params.top_k + 3, 15)
        elif segment.success_rate < 0.7:
            new_params.top_k = min(current_params.top_k + 2, 12)

        # Heuristic 2: High latency -> adjust thresholds
        if segment.avg_latency_ms > 500:
            new_params.similarity_threshold = max(
                current_params.similarity_threshold - 0.05,
                0.5,
            )

        # Heuristic 3: Complex queries benefit from reranking
        if segment.query_type == QueryType.COMPLEX:
            new_params.reranking_enabled = True
            new_params.debate_trigger_threshold = max(
                current_params.debate_trigger_threshold - 0.1,
                0.2,
            )

        # Heuristic 4: Low quality scores -> enable more processing
        if segment.avg_quality < 0.6:
            new_params.skip_retrieval_threshold = min(
                current_params.skip_retrieval_threshold + 0.05,
                0.95,
            )

        return new_params

    def _generate_reason(
        self,
        segment: QuerySegment,
        current: PolicyParameters,
        proposed: PolicyParameters,
    ) -> str:
        """Generate human-readable reason for adjustment."""
        changes = []

        if proposed.top_k != current.top_k:
            changes.append(f"top_k: {current.top_k} -> {proposed.top_k}")

        if proposed.similarity_threshold != current.similarity_threshold:
            changes.append(
                f"similarity_threshold: {current.similarity_threshold:.2f} -> "
                f"{proposed.similarity_threshold:.2f}"
            )

        if proposed.reranking_enabled != current.reranking_enabled:
            changes.append(f"reranking_enabled: {proposed.reranking_enabled}")

        if proposed.debate_trigger_threshold != current.debate_trigger_threshold:
            changes.append(
                f"debate_trigger: {current.debate_trigger_threshold:.2f} -> "
                f"{proposed.debate_trigger_threshold:.2f}"
            )

        reason = (
            f"Segment '{segment.query_type.value}' underperforming "
            f"(success rate: {segment.success_rate:.1%}). "
            f"Proposed changes: {', '.join(changes)}"
        )
        return reason

    async def apply_policy(self, policy: Policy) -> None:
        """Apply a policy, making it active.

        Deactivates the current policy and activates the new one.

        Args:
            policy: The policy to apply.
        """
        # Deactivate current policy
        if self._current_policy:
            self._current_policy.is_active = False
            self._policy_history.append(self._current_policy)

        # Activate new policy
        policy.is_active = True
        policy.deployed_at = datetime.utcnow()
        self._current_policy = policy

        if self._storage:
            await self._storage.save_policy(policy)

        logger.info(
            "Policy applied",
            extra={
                "policy_id": str(policy.policy_id),
                "version": policy.version,
                "deployed_at": policy.deployed_at.isoformat(),
            },
        )

    async def get_policy_history(self, limit: int = 100) -> list[Policy]:
        """Get policy change history for audit trail.

        Args:
            limit: Maximum number of policies to return.

        Returns:
            List of policies ordered by creation time (newest first).
        """
        if self._storage:
            return await self._storage.get_policy_history(limit)

        # Return from memory, sorted by created_at descending
        history = sorted(
            self._policy_history,
            key=lambda p: p.created_at,
            reverse=True,
        )
        return history[:limit]

    async def get_pending_policy(self, policy_id: UUID) -> Policy | None:
        """Get a pending (not yet deployed) policy.

        Args:
            policy_id: The policy ID to retrieve.

        Returns:
            The Policy if found, None otherwise.
        """
        return self._pending_policies.get(policy_id)

    async def finalize_adjustment(
        self,
        adjustment: PolicyAdjustment,
        after_metrics: dict,
        status: AdjustmentStatus,
    ) -> PolicyAdjustment:
        """Finalize an adjustment with results.

        Args:
            adjustment: The adjustment to finalize.
            after_metrics: Metrics collected after testing.
            status: Final status (deployed or rolled_back).

        Returns:
            Updated PolicyAdjustment.
        """
        adjustment.after_metrics = after_metrics
        adjustment.status = status

        logger.info(
            "Adjustment finalized",
            extra={
                "adjustment_id": str(adjustment.adjustment_id),
                "status": status.value,
                "after_metrics": after_metrics,
            },
        )

        return adjustment
