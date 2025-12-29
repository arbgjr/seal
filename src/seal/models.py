"""
SEAL Data Models

Pydantic models for the SEAL self-adapting system.
All models use modern Python 3.12+ type hints.

Sprint 23 - Deep-Thought Integration
Entities: FeedbackEvent, QuerySegment, Policy, PolicyAdjustment, ShadowTest

Research: docs/researches/pending/seal.md
"""

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, computed_field


class FeedbackType(str, Enum):
    """Types of feedback signals."""

    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    FOLLOW_UP = "follow_up"
    REFORMULATION = "reformulation"
    ABANDON = "abandon"


class QueryType(str, Enum):
    """Query classification types for segment analysis."""

    FACTUAL = "factual"
    CONVERSATIONAL = "conversational"
    COMPLEX = "complex"


class AdjustmentStatus(str, Enum):
    """Status of a policy adjustment."""

    PROPOSED = "proposed"
    SHADOW_TESTING = "shadow_testing"
    DEPLOYED = "deployed"
    ROLLED_BACK = "rolled_back"


class ShadowDecision(str, Enum):
    """Decision from shadow test evaluation."""

    DEPLOY = "deploy"
    ROLLBACK = "rollback"
    CONTINUE = "continue"


class ReflectionTokens(BaseModel):
    """Self-RAG reflection token scores.

    From Sprint 9 - Self-RAG implementation.
    """

    isrel: float = Field(ge=0.0, le=1.0, description="Is Relevant score")
    issup: float = Field(ge=0.0, le=1.0, description="Is Supported score")
    utility: float = Field(ge=0.0, le=1.0, description="Utility score")


class FeedbackEvent(BaseModel):
    """Individual feedback signal (explicit or implicit).

    FR-001: Capture explicit feedback (thumbs_up, thumbs_down)
    FR-002: Capture implicit feedback (follow_up, reformulation, abandon)
    FR-003: Log reflection tokens from Self-RAG
    """

    id: UUID = Field(default_factory=uuid4, description="Unique event identifier")
    session_id: UUID = Field(description="User session identifier for correlation")
    query: str = Field(min_length=1, description="Original user query")
    answer: str = Field(min_length=1, description="System response")
    feedback_type: FeedbackType = Field(description="Type of feedback signal")
    feedback_value: dict | None = Field(default=None, description="Additional feedback metadata")
    reflection_tokens: ReflectionTokens | None = Field(default=None, description="Self-RAG quality scores")
    query_type: QueryType | None = Field(default=None, description="Query classification")
    latency_ms: float = Field(ge=0, description="Response latency in milliseconds")
    cost_usd: float = Field(ge=0, default=0.0, description="Response cost in USD")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Event timestamp")
    tenant_id: str | None = Field(default=None, description="Multi-tenancy tenant identifier")

    @computed_field
    @property
    def is_positive(self) -> bool:
        """Check if feedback is positive."""
        return self.feedback_type == FeedbackType.THUMBS_UP

    @computed_field
    @property
    def is_negative(self) -> bool:
        """Check if feedback is explicitly negative."""
        return self.feedback_type in (FeedbackType.THUMBS_DOWN, FeedbackType.ABANDON)


class QuerySegment(BaseModel):
    """Aggregation of queries by type with success metrics.

    FR-004: Aggregate feedback by query type
    FR-005: Calculate success rate per segment
    """

    query_type: QueryType = Field(description="Query classification")
    total_count: int = Field(ge=0, description="Total feedback events in segment")
    thumbs_up_count: int = Field(ge=0, description="Positive feedback count")
    thumbs_down_count: int = Field(ge=0, description="Negative feedback count")
    neutral_count: int = Field(ge=0, default=0, description="Neutral/implicit feedback count")
    avg_quality: float = Field(ge=0.0, le=1.0, description="Average quality score from reflection tokens")
    avg_latency_ms: float = Field(ge=0, description="Average response latency")
    window_start: datetime = Field(description="Analysis window start")
    window_end: datetime = Field(description="Analysis window end")

    @computed_field
    @property
    def success_rate(self) -> float:
        """Calculate success rate as thumbs_up / (thumbs_up + thumbs_down).

        Returns 0.0 if no explicit feedback available.
        """
        explicit_total = self.thumbs_up_count + self.thumbs_down_count
        if explicit_total == 0:
            return 0.0
        return self.thumbs_up_count / explicit_total

    @computed_field
    @property
    def has_sufficient_data(self) -> bool:
        """Check if segment has minimum samples for statistical significance."""
        return self.total_count >= 30


class PolicyParameters(BaseModel):
    """Configurable RAG/LLM parameters for policy adjustment.

    FR-008: Retrieval parameters
    FR-009: Agent decision parameters
    """

    # Retrieval parameters
    top_k: int = Field(default=5, ge=1, le=50, description="Number of documents to retrieve")
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Minimum similarity for retrieval")
    reranking_enabled: bool = Field(default=True, description="Enable cross-encoder reranking")

    # Agent decision parameters
    debate_trigger_threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Threshold to trigger multi-agent debate")
    skip_retrieval_threshold: float = Field(default=0.9, ge=0.0, le=1.0, description="Confidence to skip retrieval")

    # Generation parameters
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="LLM temperature")
    max_tokens: int = Field(default=2048, ge=100, le=32000, description="Maximum response tokens")


class Policy(BaseModel):
    """Versioned configuration of parameters.

    FR-010: Version all policies with timestamps and metrics
    FR-017: Audit trail of policy changes
    FR-018: Expose policy state via API
    """

    policy_id: UUID = Field(default_factory=uuid4, description="Unique policy identifier")
    version: int = Field(ge=1, description="Policy version number")
    parameters: PolicyParameters = Field(default_factory=PolicyParameters, description="Base policy parameters")
    query_type_overrides: dict[str, PolicyParameters] = Field(default_factory=dict, description="Per-query-type parameter overrides")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Policy creation timestamp")
    deployed_at: datetime | None = Field(default=None, description="When policy was deployed (None if never)")
    is_active: bool = Field(default=False, description="Whether policy is currently active")
    success_rate: float | None = Field(default=None, ge=0.0, le=1.0, description="Measured success rate after deployment")
    created_by: str = Field(default="seal_adaptation", description="Creator: 'seal_adaptation' or 'manual'")

    def get_parameters_for_query_type(self, query_type: QueryType | str) -> PolicyParameters:
        """Get effective parameters for a query type, with overrides applied."""
        if isinstance(query_type, QueryType):
            query_type = query_type.value
        return self.query_type_overrides.get(query_type, self.parameters)

    def with_new_version(self) -> "Policy":
        """Create a new version of this policy."""
        return Policy(
            version=self.version + 1,
            parameters=self.parameters.model_copy(),
            query_type_overrides={k: v.model_copy() for k, v in self.query_type_overrides.items()},
            created_by=self.created_by,
        )


class PolicyAdjustment(BaseModel):
    """Proposed change to policy.

    FR-007: Generate adjustments based on failure patterns
    """

    adjustment_id: UUID = Field(default_factory=uuid4, description="Unique adjustment identifier")
    current_policy_id: UUID = Field(description="ID of the current policy being adjusted")
    proposed_policy_id: UUID = Field(description="ID of the proposed new policy")
    triggering_segment: str = Field(description="Query type segment that triggered adjustment")
    before_metrics: dict = Field(description="Metrics before adjustment")
    after_metrics: dict | None = Field(default=None, description="Metrics after adjustment (populated after testing)")
    status: AdjustmentStatus = Field(default=AdjustmentStatus.PROPOSED, description="Current adjustment status")
    reason: str = Field(default="", description="Human-readable reason for adjustment")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Adjustment creation timestamp")


class ShadowTestMetrics(BaseModel):
    """Metrics collected during shadow testing."""

    request_count: int = Field(default=0, ge=0, description="Total requests processed")
    success_count: int = Field(default=0, ge=0, description="Successful requests (positive feedback)")
    failure_count: int = Field(default=0, ge=0, description="Failed requests (negative feedback)")
    total_latency_ms: float = Field(default=0.0, ge=0, description="Sum of all latencies for averaging")

    @computed_field
    @property
    def success_rate(self) -> float:
        """Calculate success rate."""
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.0
        return self.success_count / total

    @computed_field
    @property
    def avg_latency_ms(self) -> float:
        """Calculate average latency."""
        if self.request_count == 0:
            return 0.0
        return self.total_latency_ms / self.request_count


class ShadowTest(BaseModel):
    """Experiment comparing current vs. proposed policy.

    FR-011: Test on configurable traffic percentage
    FR-012: Compare for configurable duration
    FR-013: Auto-rollback on regression
    FR-014: Log with statistical confidence
    """

    test_id: UUID = Field(default_factory=uuid4, description="Unique test identifier")
    adjustment_id: UUID = Field(description="Associated policy adjustment")
    traffic_percentage: float = Field(default=0.10, ge=0.01, le=0.50, description="Percentage of traffic to shadow")
    start_time: datetime = Field(default_factory=datetime.utcnow, description="Test start timestamp")
    end_time: datetime | None = Field(default=None, description="Test end timestamp (None if running)")
    duration_hours: int = Field(default=4, ge=1, le=24, description="Planned test duration")
    control_metrics: ShadowTestMetrics = Field(default_factory=ShadowTestMetrics, description="Metrics for current policy")
    variant_metrics: ShadowTestMetrics = Field(default_factory=ShadowTestMetrics, description="Metrics for proposed policy")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Statistical confidence level")
    p_value: float | None = Field(default=None, ge=0.0, le=1.0, description="P-value from statistical test")
    decision: ShadowDecision | None = Field(default=None, description="Test decision (None if running)")

    @computed_field
    @property
    def is_complete(self) -> bool:
        """Check if test has completed."""
        return self.end_time is not None and self.decision is not None

    @computed_field
    @property
    def is_significant(self) -> bool:
        """Check if results have reached statistical significance (95% confidence)."""
        return self.confidence >= 0.95

    @computed_field
    @property
    def improvement(self) -> float:
        """Calculate improvement: variant success rate - control success rate."""
        return self.variant_metrics.success_rate - self.control_metrics.success_rate
