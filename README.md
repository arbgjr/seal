# SEAL - Self-Adapting Language Models

A closed-loop feedback system that transforms static RAG systems into continuously self-improving intelligent agents.

## Overview

SEAL (Self-Adapting Language Models) provides a complete framework for:

- **Feedback Collection**: Capture user feedback (thumbs up/down, ratings, implicit signals)
- **Segment Analysis**: Aggregate feedback by query type to detect underperforming patterns
- **Policy Engine**: Generate parameter adjustments based on performance analysis
- **Shadow Testing**: A/B test proposed changes with statistical confidence
- **Gradual Deployment**: Safely roll out improvements with staged rollouts and rollback

## Installation

```bash
pip install git+https://github.com/arbgjr/seal.git
```

Or add to `pyproject.toml`:

```toml
[project.dependencies]
seal = { git = "https://github.com/arbgjr/seal.git" }
```

## Quick Start

```python
from seal import (
    FeedbackCollector,
    SegmentAnalyzer,
    PolicyEngine,
    ShadowTester,
    Deployer,
    AdaptationLoop,
    FeedbackEvent,
    FeedbackType,
    QueryType,
)

# Initialize components
collector = FeedbackCollector()
analyzer = SegmentAnalyzer(feedback_collector=collector, min_samples=30)
engine = PolicyEngine()
tester = ShadowTester(confidence_threshold=0.95)
deployer = Deployer(stage_duration_minutes=15)

# Create adaptation loop
loop = AdaptationLoop(
    feedback_collector=collector,
    segment_analyzer=analyzer,
    policy_engine=engine,
    shadow_tester=tester,
    deployer=deployer,
)

# Log user feedback
event = FeedbackEvent(
    query="How to configure a firewall?",
    answer="To configure a firewall, follow these steps...",
    feedback_type=FeedbackType.THUMBS_UP,
    query_type=QueryType.COMPLEX,
    latency_ms=150.0,
)
await collector.log_feedback(event)

# Run adaptation cycle
await loop.run_adaptation_cycle()
```

## Core Components

### FeedbackCollector

Collects and stores user feedback events with support for:

- Explicit feedback (thumbs up/down, ratings)
- Implicit signals (dwell time, regenerations)
- Self-RAG reflection tokens (ISREL, ISSUP, UTILITY)

```python
from seal import FeedbackCollector, FeedbackEvent, FeedbackType

collector = FeedbackCollector()

# Log positive feedback
await collector.log_feedback(FeedbackEvent(
    query="What is SSL?",
    answer="SSL is...",
    feedback_type=FeedbackType.THUMBS_UP,
    latency_ms=100.0,
))

# Get feedback within time window
feedback = await collector.get_feedback(window_hours=24)
```

### SegmentAnalyzer

Aggregates feedback by query type and detects underperforming segments:

```python
from seal import SegmentAnalyzer

analyzer = SegmentAnalyzer(
    feedback_collector=collector,
    min_samples=30,  # Minimum for statistical significance
)

# Analyze all segments
segments = await analyzer.analyze_segments(window_hours=24)

# Detect underperforming (success rate < 70%)
underperforming = await analyzer.detect_underperforming(threshold=0.70)
```

### PolicyEngine

Manages versioned policies and generates adjustments:

```python
from seal import PolicyEngine

engine = PolicyEngine()

# Get current policy
policy = await engine.get_current_policy()

# Generate adjustment for underperforming segment
adjustment = await engine.generate_adjustment(underperforming_segment)

# Apply new policy
await engine.apply_policy(new_policy)
```

### ShadowTester

Runs A/B tests with statistical confidence:

```python
from seal import ShadowTester

tester = ShadowTester(confidence_threshold=0.95)

# Start shadow test
test = await tester.start_shadow_test(adjustment, traffic_pct=0.10)

# Check if session should use variant
use_variant = await tester.should_route_to_shadow(session_id)

# Record metrics
await tester.record_shadow_metrics(
    test_id=test.test_id,
    is_variant=use_variant,
    success=True,
    latency_ms=100.0,
)

# Evaluate results
decision = await tester.evaluate_shadow_test(test)
# Returns: "deploy", "rollback", or "continue"
```

### Deployer

Handles gradual rollout with audit trail:

```python
from seal import Deployer

deployer = Deployer(stage_duration_minutes=15)

# Deploy with gradual rollout
await deployer.deploy_policy(
    policy,
    stages=[0.10, 0.50, 1.0],  # 10% -> 50% -> 100%
)

# Rollback if needed
await deployer.rollback_policy(policy, reason="Performance regression")

# Check deployment status
status = await deployer.get_deployment_status(policy)
```

## Data Models

### FeedbackEvent

```python
@dataclass
class FeedbackEvent:
    session_id: UUID
    query: str
    answer: str
    feedback_type: FeedbackType  # THUMBS_UP, THUMBS_DOWN, etc.
    query_type: QueryType | None  # FACTUAL, CONVERSATIONAL, COMPLEX
    latency_ms: float
    timestamp: datetime
    reflection_tokens: ReflectionTokens | None
    metadata: dict[str, Any]
```

### QuerySegment

```python
@dataclass
class QuerySegment:
    query_type: QueryType
    total_count: int
    thumbs_up_count: int
    thumbs_down_count: int
    success_rate: float  # Computed property
    avg_quality: float
    avg_latency_ms: float
```

### Policy

```python
@dataclass
class Policy:
    version: int
    parameters: PolicyParameters
    query_type_overrides: dict[str, PolicyParameters]
    is_active: bool
    created_at: datetime
    deployed_at: datetime | None
```

### PolicyParameters

```python
@dataclass
class PolicyParameters:
    top_k: int = 5
    similarity_threshold: float = 0.7
    reranking_enabled: bool = True
    debate_trigger_threshold: float = 0.3
    skip_retrieval_threshold: float = 0.9
    temperature: float = 0.7
    max_tokens: int = 2048
```

## Protocols

SEAL uses protocols for dependency injection, allowing integration with any storage backend:

```python
from seal import StorageProtocol, FeedbackCollectorProtocol

class MyStorage:
    """Custom storage implementation."""

    async def save_feedback(self, event: FeedbackEvent) -> None:
        # Your storage logic
        pass

    async def get_feedback(self, window_hours: int) -> list[FeedbackEvent]:
        # Your retrieval logic
        pass

# Use custom storage
collector = FeedbackCollector(storage=MyStorage())
```

## Configuration

SEAL can be configured via environment variables:

```bash
# Feedback analysis
SEAL_FEEDBACK_WINDOW_HOURS=24
SEAL_MIN_SAMPLES_FOR_ANALYSIS=30
SEAL_UNDERPERFORMING_THRESHOLD=0.70

# Shadow testing
SEAL_SHADOW_TRAFFIC_PERCENTAGE=0.10
SEAL_SHADOW_CONFIDENCE_THRESHOLD=0.95

# Gradual rollout
SEAL_ROLLOUT_STAGES="0.10,0.50,1.0"
SEAL_ROLLOUT_STAGE_DURATION_MINUTES=15

# Oscillation detection
SEAL_OSCILLATION_WINDOW_HOURS=72
SEAL_MAX_OSCILLATIONS=3
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=seal --cov-report=html

# Run specific test categories
pytest -m unit          # Unit tests only
pytest -m integration   # Integration tests only
pytest -m contract      # Contract tests only
```

## Architecture

```
┌─────────────────┐     ┌──────────────────┐
│  User Feedback  │────▶│ FeedbackCollector│
└─────────────────┘     └────────┬─────────┘
                                 │
                                 ▼
                        ┌──────────────────┐
                        │ SegmentAnalyzer  │
                        └────────┬─────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
           ┌───────────────┐         ┌───────────────┐
           │ PolicyEngine  │         │ ShadowTester  │
           └───────┬───────┘         └───────┬───────┘
                   │                         │
                   └────────────┬────────────┘
                                ▼
                        ┌───────────────┐
                        │   Deployer    │
                        └───────────────┘
                                │
                                ▼
                        ┌───────────────┐
                        │ Production RAG│
                        └───────────────┘
```

## Deep-Thought Integration

SEAL integrates with Deep-Thought via the SEALAdapter:

```python
from src.services.seal_adapter import get_seal_adapter

adapter = get_seal_adapter()

# Log feedback from Deep-Thought
await adapter.log_feedback(
    session_id=session_uuid,
    query=query_text,
    answer=response_text,
    is_positive=True,
    latency_ms=150.0,
)

# Run adaptation cycle
result = await adapter.run_adaptation_cycle()

# Get statistics
stats = await adapter.get_stats()
```

## API Endpoints (via Deep-Thought)

When integrated with Deep-Thought:

- `GET /api/v1/analytics/seal` - Get SEAL system statistics
- `POST /api/v1/analytics/seal/adapt` - Trigger manual adaptation cycle

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Write tests first (TDD)
4. Implement the feature
5. Run tests and ensure coverage
6. Submit a pull request

## Sprint 23 - Deep-Thought Integration

This package was created as part of Sprint 23 to enable self-adaptation in the Deep-Thought intelligent knowledge processing system.
