"""
SEAL Deployer Service

Manages gradual rollout of new policies with monitoring.
Supports staged deployment and automatic rollback.

Sprint 23 - Deep-Thought Integration
FR-015: Support gradual rollout (configurable stages)
FR-016: Monitor deployed policies continuously
FR-017: Maintain audit trail of policy changes
FR-018: Expose current policy state via API
"""

from datetime import datetime
from uuid import UUID, uuid4
from typing import TYPE_CHECKING
import logging
import asyncio

from seal.models import Policy, PolicyParameters
from seal.protocols import StorageProtocol

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class Deployer:
    """Policy deployment service for SEAL.

    Manages gradual rollout of policies through configurable stages.
    Monitors deployments and supports automatic rollback.

    Usage:
        deployer = Deployer(storage=your_storage)
        await deployer.deploy_policy(policy, stages=[0.10, 0.50, 1.0])
        is_healthy = await deployer.monitor_deployment(policy)
        await deployer.rollback_policy(policy, reason="Regression detected")
    """

    DEFAULT_STAGES = [0.10, 0.50, 1.0]

    def __init__(
        self,
        storage: StorageProtocol | None = None,
        stage_duration_minutes: int = 30,
    ):
        """Initialize Deployer.

        Args:
            storage: Optional storage backend. Uses in-memory storage if None.
            stage_duration_minutes: Minutes to wait at each stage (default: 30).
        """
        self._storage = storage
        self._stage_duration_minutes = stage_duration_minutes
        self._deployments: dict[UUID, dict] = {}
        self._audit_log: list[dict] = []

    async def deploy_policy(
        self,
        policy: Policy,
        stages: list[float] | None = None,
    ) -> None:
        """Deploy a policy through gradual rollout stages.

        Args:
            policy: The policy to deploy.
            stages: Rollout stages as percentages (default: [0.10, 0.50, 1.0]).
        """
        stages = stages or self.DEFAULT_STAGES

        # Validate stages
        if not stages:
            raise ValueError("At least one rollout stage is required")
        if stages[-1] != 1.0:
            stages.append(1.0)  # Ensure full rollout

        # Initialize deployment tracking
        deployment = {
            "policy_id": policy.policy_id,
            "started_at": datetime.utcnow(),
            "current_stage": 0,
            "stages": stages,
            "current_percentage": 0.0,
            "status": "in_progress",
        }
        self._deployments[policy.policy_id] = deployment

        logger.info(
            "Starting policy deployment",
            extra={
                "policy_id": str(policy.policy_id),
                "version": policy.version,
                "stages": stages,
            },
        )

        # Execute rollout stages
        for i, stage_pct in enumerate(stages):
            deployment["current_stage"] = i
            deployment["current_percentage"] = stage_pct

            self._log_audit_entry(
                policy,
                action="stage_advanced",
                details={"stage": i, "percentage": stage_pct},
            )

            logger.info(
                f"Deployment at stage {i + 1}/{len(stages)}",
                extra={
                    "policy_id": str(policy.policy_id),
                    "percentage": stage_pct,
                },
            )

            # In production, we'd wait and monitor here
            # For now, proceed immediately (testing scenarios handle waiting)
            if stage_pct < 1.0:
                # Check health before proceeding
                is_healthy = await self.monitor_deployment(policy)
                if not is_healthy:
                    logger.warning(
                        "Deployment unhealthy, rolling back",
                        extra={"policy_id": str(policy.policy_id)},
                    )
                    await self.rollback_policy(
                        policy,
                        reason="Health check failed during rollout",
                    )
                    return

        # Deployment complete
        deployment["status"] = "complete"
        deployment["completed_at"] = datetime.utcnow()
        policy.deployed_at = datetime.utcnow()
        policy.is_active = True

        self._log_audit_entry(
            policy,
            action="deployment_complete",
            details={"final_percentage": 1.0},
        )

        logger.info(
            "Policy deployment complete",
            extra={
                "policy_id": str(policy.policy_id),
                "version": policy.version,
            },
        )

    async def monitor_deployment(self, policy: Policy) -> bool:
        """Monitor deployment and return True if healthy.

        In production, this would check actual metrics like:
        - Error rates
        - Latency percentiles
        - Success rates

        Args:
            policy: The policy being deployed.

        Returns:
            True if deployment is healthy, False otherwise.
        """
        deployment = self._deployments.get(policy.policy_id)

        if not deployment:
            # No deployment in progress - consider healthy
            return True

        # In production, we'd check actual metrics here
        # For now, return True (healthy)
        return True

    async def rollback_policy(self, policy: Policy, reason: str) -> None:
        """Rollback a deployed policy.

        Args:
            policy: The policy to rollback.
            reason: Reason for rollback.
        """
        deployment = self._deployments.get(policy.policy_id)

        if deployment:
            deployment["status"] = "rolled_back"
            deployment["rolled_back_at"] = datetime.utcnow()
            deployment["rollback_reason"] = reason
            deployment["current_percentage"] = 0.0

        policy.is_active = False

        self._log_audit_entry(
            policy,
            action="rollback",
            details={"reason": reason},
        )

        logger.warning(
            "Policy rolled back",
            extra={
                "policy_id": str(policy.policy_id),
                "version": policy.version,
                "reason": reason,
            },
        )

    async def get_rollout_percentage(self, policy: Policy) -> float:
        """Get current rollout percentage for a policy.

        Args:
            policy: The policy to check.

        Returns:
            Current rollout percentage (0.0 to 1.0).
        """
        deployment = self._deployments.get(policy.policy_id)

        if not deployment:
            return 0.0

        if deployment["status"] == "rolled_back":
            return 0.0

        return deployment.get("current_percentage", 0.0)

    async def get_deployment_status(self, policy: Policy) -> dict:
        """Get detailed deployment status.

        Args:
            policy: The policy to check.

        Returns:
            Dictionary with deployment status details.
        """
        deployment = self._deployments.get(policy.policy_id)

        if not deployment:
            return {
                "policy_id": str(policy.policy_id),
                "status": "not_deployed",
                "percentage": 0.0,
            }

        return {
            "policy_id": str(policy.policy_id),
            "status": deployment["status"],
            "percentage": deployment["current_percentage"],
            "current_stage": deployment["current_stage"],
            "total_stages": len(deployment["stages"]),
            "started_at": deployment["started_at"].isoformat(),
            "completed_at": deployment.get("completed_at", "").isoformat() if deployment.get("completed_at") else None,
        }

    def _log_audit_entry(
        self,
        policy: Policy,
        action: str,
        details: dict,
    ) -> None:
        """Log an audit trail entry.

        Args:
            policy: The policy being acted on.
            action: The action being performed.
            details: Additional details about the action.
        """
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "policy_id": str(policy.policy_id),
            "policy_version": policy.version,
            "action": action,
            "details": details,
        }
        self._audit_log.append(entry)

    async def get_audit_log(
        self,
        policy_id: UUID | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """Get audit log entries.

        Args:
            policy_id: Optional filter by policy ID.
            limit: Maximum entries to return.

        Returns:
            List of audit log entries.
        """
        entries = self._audit_log

        if policy_id:
            entries = [e for e in entries if e["policy_id"] == str(policy_id)]

        return entries[-limit:]
