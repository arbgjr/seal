"""
SEAL: Self-Adapting Language Models

A closed-loop feedback system for continuous RAG improvement.
Transforms RAG systems from "train-once-deploy" to continuous adaptation.

Sprint 23 - Deep-Thought Integration
Research: docs/researches/pending/seal.md
arXiv: SEAL-SelfAdaptingLanguageModelsv2.pdf

Components:
- FeedbackCollector: Capture explicit (thumbs) + implicit (reformulation) signals
- SegmentAnalyzer: Query segment aggregation and underperformance detection
- PolicyEngine: Automatic policy adjustment generation
- ShadowTester: A/B testing with 95% statistical confidence
- Deployer: Gradual rollout (10% -> 50% -> 100%)
- AdaptationLoop: Main orchestrator for continuous improvement

Usage:
    from seal import (
        FeedbackEvent,
        QuerySegment,
        Policy,
        FeedbackCollector,
        AdaptationLoop,
    )

    # Log feedback
    collector = FeedbackCollector(storage=your_storage)
    await collector.log_feedback(FeedbackEvent(...))

    # Run adaptation
    loop = AdaptationLoop(collector=collector, ...)
    await loop.run_adaptation_cycle()
"""

from seal.models import (
    FeedbackEvent,
    FeedbackType,
    QuerySegment,
    QueryType,
    Policy,
    PolicyAdjustment,
    AdjustmentStatus,
    ShadowTest,
    ShadowDecision,
)
from seal.protocols import (
    FeedbackCollectorProtocol,
    SegmentAnalyzerProtocol,
    PolicyEngineProtocol,
    ShadowTesterProtocol,
    DeployerProtocol,
    StorageProtocol,
)
from seal.exceptions import (
    SEALError,
    InsufficientDataError,
    PolicyOscillationError,
    ShadowTestFailedError,
    ConfigurationError,
)
from seal.feedback_collector import FeedbackCollector
from seal.segment_analyzer import SegmentAnalyzer
from seal.policy_engine import PolicyEngine
from seal.shadow_tester import ShadowTester
from seal.deployer import Deployer
from seal.adaptation_loop import AdaptationLoop

__version__ = "0.1.0"
__all__ = [
    # Models
    "FeedbackEvent",
    "FeedbackType",
    "QuerySegment",
    "QueryType",
    "Policy",
    "PolicyAdjustment",
    "AdjustmentStatus",
    "ShadowTest",
    "ShadowDecision",
    # Protocols
    "FeedbackCollectorProtocol",
    "SegmentAnalyzerProtocol",
    "PolicyEngineProtocol",
    "ShadowTesterProtocol",
    "DeployerProtocol",
    "StorageProtocol",
    # Services
    "FeedbackCollector",
    "SegmentAnalyzer",
    "PolicyEngine",
    "ShadowTester",
    "Deployer",
    "AdaptationLoop",
    # Exceptions
    "SEALError",
    "InsufficientDataError",
    "PolicyOscillationError",
    "ShadowTestFailedError",
    "ConfigurationError",
]
