"""
Integration tests for SEAL gradual rollout.

T039: Test gradual deployment progression and rollback.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import Policy, PolicyParameters
from seal.deployer import Deployer


@pytest.fixture
def deployer():
    """Create a Deployer for integration testing."""
    return Deployer(stage_duration_minutes=0)  # No wait for testing


@pytest.fixture
def sample_policy():
    """Create a sample policy for deployment testing."""
    return Policy(
        version=2,
        parameters=PolicyParameters(top_k=8, reranking_enabled=True),
    )


@pytest.mark.integration
class TestGradualRollout:
    """Integration tests for gradual deployment rollout."""

    @pytest.mark.asyncio
    async def test_default_rollout_stages(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given default stages, when deployed, then progresses 10->50->100."""
        # Given: Default stages [0.10, 0.50, 1.0]

        # When: Deploy policy
        await deployer.deploy_policy(sample_policy)

        # Then: Should be at 100%
        percentage = await deployer.get_rollout_percentage(sample_policy)
        assert percentage == 1.0

        # And: Policy should be active
        assert sample_policy.is_active is True
        assert sample_policy.deployed_at is not None

    @pytest.mark.asyncio
    async def test_custom_rollout_stages(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given custom stages, when deployed, then follows custom progression."""
        # Given: Custom stages
        custom_stages = [0.05, 0.15, 0.30, 0.60, 1.0]

        # When: Deploy with custom stages
        await deployer.deploy_policy(sample_policy, stages=custom_stages)

        # Then: Should complete at 100%
        percentage = await deployer.get_rollout_percentage(sample_policy)
        assert percentage == 1.0

    @pytest.mark.asyncio
    async def test_single_stage_immediate_deploy(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given single stage [1.0], when deployed, then immediate full rollout."""
        # When: Deploy with immediate rollout
        await deployer.deploy_policy(sample_policy, stages=[1.0])

        # Then: Should be at 100% immediately
        percentage = await deployer.get_rollout_percentage(sample_policy)
        assert percentage == 1.0

    @pytest.mark.asyncio
    async def test_deployment_status_tracking(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given deployment, when checking status, then accurate info returned."""
        # When: Deploy policy
        await deployer.deploy_policy(sample_policy)

        # Then: Status should reflect completion
        status = await deployer.get_deployment_status(sample_policy)
        assert status["status"] == "complete"
        assert status["percentage"] == 1.0
        assert status["policy_id"] == str(sample_policy.policy_id)

    @pytest.mark.asyncio
    async def test_not_deployed_status(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given policy not deployed, when checking status, then shows not_deployed."""
        # When: Check status without deploying
        status = await deployer.get_deployment_status(sample_policy)

        # Then: Should show not deployed
        assert status["status"] == "not_deployed"
        assert status["percentage"] == 0.0


@pytest.mark.integration
class TestRollbackIntegration:
    """Integration tests for deployment rollback."""

    @pytest.mark.asyncio
    async def test_rollback_deployed_policy(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given deployed policy, when rollback, then returns to 0%."""
        # Given: Deployed policy
        await deployer.deploy_policy(sample_policy)
        assert await deployer.get_rollout_percentage(sample_policy) == 1.0

        # When: Rollback
        await deployer.rollback_policy(sample_policy, reason="Integration test rollback")

        # Then: Should be at 0%
        percentage = await deployer.get_rollout_percentage(sample_policy)
        assert percentage == 0.0

        # And: Policy should be inactive
        assert sample_policy.is_active is False

    @pytest.mark.asyncio
    async def test_rollback_reason_logged(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given rollback with reason, when audit checked, then reason recorded."""
        # Given: Deployed policy
        await deployer.deploy_policy(sample_policy)

        # When: Rollback with reason
        reason = "Performance regression detected in shadow test"
        await deployer.rollback_policy(sample_policy, reason=reason)

        # Then: Audit log should contain reason
        audit_log = await deployer.get_audit_log(policy_id=sample_policy.policy_id)
        rollback_entry = next(
            (e for e in audit_log if e["action"] == "rollback"),
            None,
        )
        assert rollback_entry is not None
        assert rollback_entry["details"]["reason"] == reason

    @pytest.mark.asyncio
    async def test_status_after_rollback(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given rollback, when checking status, then shows rolled_back."""
        # Given: Deployed then rolled back
        await deployer.deploy_policy(sample_policy)
        await deployer.rollback_policy(sample_policy, reason="Test")

        # When: Check status
        status = await deployer.get_deployment_status(sample_policy)

        # Then: Should show rolled back status
        assert status["status"] == "rolled_back"
        assert status["percentage"] == 0.0


@pytest.mark.integration
class TestAuditTrail:
    """Integration tests for deployment audit trail."""

    @pytest.mark.asyncio
    async def test_audit_log_records_stages(
        self,
        deployer,
        sample_policy,
    ):
        """Test: Given deployment, when checking audit, then all stages recorded."""
        # When: Deploy with 3 stages
        await deployer.deploy_policy(sample_policy, stages=[0.10, 0.50, 1.0])

        # Then: Audit log should have entries for each stage
        audit_log = await deployer.get_audit_log(policy_id=sample_policy.policy_id)

        stage_entries = [e for e in audit_log if e["action"] == "stage_advanced"]
        assert len(stage_entries) == 3

        # Final entry should be deployment complete
        complete_entries = [e for e in audit_log if e["action"] == "deployment_complete"]
        assert len(complete_entries) == 1

    @pytest.mark.asyncio
    async def test_audit_log_limit(
        self,
        deployer,
    ):
        """Test: Given many deployments, when querying with limit, then respects limit."""
        # Given: Multiple deployments
        for i in range(10):
            policy = Policy(version=i + 1, parameters=PolicyParameters())
            await deployer.deploy_policy(policy)

        # When: Query with limit
        audit_log = await deployer.get_audit_log(limit=5)

        # Then: Should return at most 5 entries
        assert len(audit_log) <= 5

    @pytest.mark.asyncio
    async def test_audit_log_filter_by_policy(
        self,
        deployer,
    ):
        """Test: Given multiple policies, when filtering by ID, then only that policy."""
        # Given: Two different policies deployed
        policy1 = Policy(version=1, parameters=PolicyParameters(top_k=5))
        policy2 = Policy(version=2, parameters=PolicyParameters(top_k=10))

        await deployer.deploy_policy(policy1)
        await deployer.deploy_policy(policy2)

        # When: Filter by policy1
        audit_log = await deployer.get_audit_log(policy_id=policy1.policy_id)

        # Then: Should only contain policy1 entries
        for entry in audit_log:
            assert entry["policy_id"] == str(policy1.policy_id)
