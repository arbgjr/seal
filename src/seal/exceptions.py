"""
SEAL Exceptions

Custom exceptions for the SEAL self-adapting system.
All exceptions inherit from SEALError for easy catching.

Sprint 23 - Deep-Thought Integration
"""


class SEALError(Exception):
    """Base exception for all SEAL errors."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class InsufficientDataError(SEALError):
    """Raised when there's not enough data for statistical significance.

    Requires minimum 30 samples per query segment for reliable analysis.
    """

    def __init__(self, segment: str, sample_count: int, min_required: int = 30):
        super().__init__(
            f"Insufficient data for segment '{segment}': {sample_count} samples (min: {min_required})",
            details={"segment": segment, "sample_count": sample_count, "min_required": min_required},
        )
        self.segment = segment
        self.sample_count = sample_count
        self.min_required = min_required


class PolicyOscillationError(SEALError):
    """Raised when policy adjustments flip-flop between values.

    Indicates the system cannot find a stable optimum and requires human review.
    """

    def __init__(self, policy_id: str, parameter: str, values: list):
        super().__init__(
            f"Policy oscillation detected for '{parameter}' in policy {policy_id}",
            details={"policy_id": policy_id, "parameter": parameter, "oscillating_values": values},
        )
        self.policy_id = policy_id
        self.parameter = parameter
        self.values = values


class ShadowTestFailedError(SEALError):
    """Raised when shadow testing fails to reach statistical confidence.

    May indicate insufficient traffic or too short testing duration.
    """

    def __init__(self, test_id: str, confidence: float, required_confidence: float = 0.95):
        super().__init__(
            f"Shadow test {test_id} failed: confidence {confidence:.2%} < required {required_confidence:.2%}",
            details={"test_id": test_id, "confidence": confidence, "required_confidence": required_confidence},
        )
        self.test_id = test_id
        self.confidence = confidence
        self.required_confidence = required_confidence


class ConfigurationError(SEALError):
    """Raised when SEAL configuration is invalid."""

    def __init__(self, parameter: str, value: str, reason: str):
        super().__init__(
            f"Invalid configuration for '{parameter}': {value}. {reason}",
            details={"parameter": parameter, "value": value, "reason": reason},
        )
        self.parameter = parameter
        self.value = value
        self.reason = reason


class StorageError(SEALError):
    """Raised when storage operations fail."""

    def __init__(self, operation: str, entity: str, reason: str):
        super().__init__(
            f"Storage {operation} failed for {entity}: {reason}",
            details={"operation": operation, "entity": entity, "reason": reason},
        )
        self.operation = operation
        self.entity = entity
        self.reason = reason


class AdaptationError(SEALError):
    """Raised when the adaptation loop encounters an error."""

    def __init__(self, phase: str, reason: str):
        super().__init__(
            f"Adaptation failed in phase '{phase}': {reason}",
            details={"phase": phase, "reason": reason},
        )
        self.phase = phase
        self.reason = reason
