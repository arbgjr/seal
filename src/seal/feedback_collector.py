"""
SEAL FeedbackCollector Service

Collects and stores feedback events from user interactions.
Supports both explicit (thumbs up/down) and implicit (reformulation, abandon) signals.

Sprint 23 - Deep-Thought Integration
FR-001: Capture explicit feedback signals
FR-002: Capture implicit feedback signals
FR-003: Log reflection token scores from Self-RAG

Performance: All operations must complete in <50ms (async, non-blocking)
"""

from datetime import datetime, timedelta
from typing import TYPE_CHECKING
import logging

from seal.models import FeedbackEvent, FeedbackType, QueryType
from seal.protocols import StorageProtocol

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class FeedbackCollector:
    """Feedback collection service for SEAL.

    Captures both explicit (thumbs up/down) and implicit (reformulation, abandon)
    feedback signals. All operations are async and non-blocking.

    Usage:
        collector = FeedbackCollector(storage=your_storage)
        await collector.log_feedback(FeedbackEvent(...))
        feedback = await collector.get_feedback(window_hours=24)
    """

    def __init__(self, storage: StorageProtocol | None = None):
        """Initialize FeedbackCollector.

        Args:
            storage: Optional storage backend. Uses in-memory storage if None.
        """
        self._storage = storage
        self._memory_store: list[FeedbackEvent] = []  # In-memory fallback

    async def log_feedback(self, event: FeedbackEvent) -> None:
        """Log a feedback event asynchronously.

        Must complete in <50ms to avoid impacting response time.

        Args:
            event: The feedback event to log.
        """
        if self._storage:
            await self._storage.save_feedback(event)
        else:
            self._memory_store.append(event)

        logger.debug(
            "Feedback logged",
            extra={
                "feedback_id": str(event.id),
                "feedback_type": event.feedback_type.value,
                "query_type": event.query_type.value if event.query_type else None,
                "session_id": str(event.session_id),
            },
        )

    async def get_feedback(self, window_hours: int = 24) -> list[FeedbackEvent]:
        """Get feedback events from the specified time window.

        Args:
            window_hours: Number of hours to look back (default: 24).

        Returns:
            List of FeedbackEvent objects within the time window.
        """
        window_start = datetime.utcnow() - timedelta(hours=window_hours)
        window_end = datetime.utcnow()

        if self._storage:
            return await self._storage.get_feedback(window_start, window_end)
        else:
            return [
                e for e in self._memory_store
                if window_start <= e.timestamp <= window_end
            ]

    async def get_feedback_by_type(
        self,
        query_type: str,
        window_hours: int = 24,
    ) -> list[FeedbackEvent]:
        """Get feedback events filtered by query type.

        Args:
            query_type: The query type to filter by (factual, conversational, complex).
            window_hours: Number of hours to look back (default: 24).

        Returns:
            List of FeedbackEvent objects matching the query type.
        """
        window_start = datetime.utcnow() - timedelta(hours=window_hours)
        window_end = datetime.utcnow()

        if self._storage:
            return await self._storage.get_feedback(window_start, window_end, query_type)
        else:
            # Convert string to QueryType enum
            try:
                qt = QueryType(query_type)
            except ValueError:
                return []

            return [
                e for e in self._memory_store
                if window_start <= e.timestamp <= window_end
                and e.query_type == qt
            ]

    async def get_feedback_stats(self, window_hours: int = 24) -> dict:
        """Get aggregated feedback statistics.

        Args:
            window_hours: Number of hours to look back.

        Returns:
            Dictionary with feedback statistics.
        """
        feedback = await self.get_feedback(window_hours)

        stats = {
            "total_count": len(feedback),
            "thumbs_up": sum(1 for f in feedback if f.feedback_type == FeedbackType.THUMBS_UP),
            "thumbs_down": sum(1 for f in feedback if f.feedback_type == FeedbackType.THUMBS_DOWN),
            "follow_up": sum(1 for f in feedback if f.feedback_type == FeedbackType.FOLLOW_UP),
            "reformulation": sum(1 for f in feedback if f.feedback_type == FeedbackType.REFORMULATION),
            "abandon": sum(1 for f in feedback if f.feedback_type == FeedbackType.ABANDON),
            "by_query_type": {},
        }

        # Group by query type
        for qt in QueryType:
            qt_feedback = [f for f in feedback if f.query_type == qt]
            stats["by_query_type"][qt.value] = len(qt_feedback)

        return stats

    def clear(self) -> None:
        """Clear in-memory storage (for testing)."""
        self._memory_store.clear()
