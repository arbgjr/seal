"""
Contract tests for Policy schema.

T008: Validate Policy matches API contract
TDD: These tests MUST FAIL before implementation
"""

import pytest
from datetime import datetime
from uuid import uuid4

from seal.models import Policy, PolicyParameters, QueryType


@pytest.mark.contract
class TestPolicyContract:
    """Contract tests for Policy model."""

    def test_policy_required_fields(self):
        """Validate required fields are enforced."""
        policy = Policy(version=1)
        assert policy.policy_id is not None
        assert policy.version == 1
        assert policy.parameters is not None
        assert policy.created_at is not None
        assert policy.is_active is False

    def test_policy_parameters_defaults(self):
        """Validate PolicyParameters defaults."""
        params = PolicyParameters()
        assert params.top_k == 5
        assert params.similarity_threshold == 0.7
        assert params.reranking_enabled is True
        assert params.debate_trigger_threshold == 0.3
        assert params.skip_retrieval_threshold == 0.9
        assert params.temperature == 0.7
        assert params.max_tokens == 2048

    def test_policy_parameters_validation(self):
        """Validate PolicyParameters field constraints."""
        # Valid parameters
        valid = PolicyParameters(
            top_k=10,
            similarity_threshold=0.8,
            temperature=1.0,
        )
        assert valid.top_k == 10

        # Invalid top_k
        with pytest.raises(ValueError):
            PolicyParameters(top_k=0)  # Must be >= 1

        with pytest.raises(ValueError):
            PolicyParameters(top_k=100)  # Must be <= 50

        # Invalid similarity_threshold
        with pytest.raises(ValueError):
            PolicyParameters(similarity_threshold=1.5)  # Must be <= 1.0

    def test_policy_version_increment(self):
        """Validate version increment creates new policy."""
        policy_v1 = Policy(version=1)
        policy_v2 = policy_v1.with_new_version()
        assert policy_v2.version == 2
        assert policy_v2.policy_id != policy_v1.policy_id
        assert policy_v2.is_active is False

    def test_policy_query_type_overrides(self):
        """Validate query type specific parameter overrides."""
        policy = Policy(
            version=1,
            parameters=PolicyParameters(top_k=5),
            query_type_overrides={
                "complex": PolicyParameters(top_k=10, reranking_enabled=True),
                "factual": PolicyParameters(top_k=3),
            },
        )
        # Base parameters
        base = policy.get_parameters_for_query_type("conversational")
        assert base.top_k == 5

        # Overridden parameters
        complex_params = policy.get_parameters_for_query_type(QueryType.COMPLEX)
        assert complex_params.top_k == 10

        factual_params = policy.get_parameters_for_query_type("factual")
        assert factual_params.top_k == 3

    def test_policy_is_active_default(self):
        """Validate is_active defaults to False."""
        policy = Policy(version=1)
        assert policy.is_active is False
        assert policy.deployed_at is None

    def test_policy_success_rate_optional(self):
        """Validate success_rate is optional."""
        policy = Policy(version=1)
        assert policy.success_rate is None

        policy_with_rate = Policy(version=1, success_rate=0.85)
        assert policy_with_rate.success_rate == 0.85

    def test_policy_success_rate_bounds(self):
        """Validate success_rate must be 0.0-1.0."""
        with pytest.raises(ValueError):
            Policy(version=1, success_rate=1.5)

        with pytest.raises(ValueError):
            Policy(version=1, success_rate=-0.1)

    def test_policy_created_by_default(self):
        """Validate created_by defaults to 'seal_adaptation'."""
        policy = Policy(version=1)
        assert policy.created_by == "seal_adaptation"

    def test_policy_serialization(self):
        """Validate JSON serialization/deserialization."""
        policy = Policy(
            version=1,
            parameters=PolicyParameters(top_k=8),
            is_active=True,
            success_rate=0.82,
        )
        json_data = policy.model_dump_json()
        restored = Policy.model_validate_json(json_data)
        assert restored.version == policy.version
        assert restored.parameters.top_k == 8
        assert restored.is_active is True
        assert restored.success_rate == 0.82


@pytest.mark.contract
class TestPolicyParametersContract:
    """Contract tests for PolicyParameters model."""

    def test_top_k_range(self):
        """Validate top_k must be 1-50."""
        assert PolicyParameters(top_k=1).top_k == 1
        assert PolicyParameters(top_k=50).top_k == 50

    def test_similarity_threshold_range(self):
        """Validate similarity_threshold must be 0.0-1.0."""
        assert PolicyParameters(similarity_threshold=0.0).similarity_threshold == 0.0
        assert PolicyParameters(similarity_threshold=1.0).similarity_threshold == 1.0

    def test_temperature_range(self):
        """Validate temperature must be 0.0-2.0."""
        assert PolicyParameters(temperature=0.0).temperature == 0.0
        assert PolicyParameters(temperature=2.0).temperature == 2.0

    def test_max_tokens_range(self):
        """Validate max_tokens must be 100-32000."""
        assert PolicyParameters(max_tokens=100).max_tokens == 100
        assert PolicyParameters(max_tokens=32000).max_tokens == 32000
