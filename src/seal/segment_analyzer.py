"""
SEAL SegmentAnalyzer Service

Analyzes feedback by query segment and detects underperforming segments.
Aggregates feedback by query type for pattern detection.

Sprint 23 - Deep-Thought Integration
FR-004: Aggregate feedback by query type
FR-005: Calculate success rate per query segment
FR-006: Detect underperforming query segments
"""

from datetime import datetime, timedelta
from typing import TYPE_CHECKING
import logging

from seal.models import FeedbackEvent, FeedbackType, QueryType, QuerySegment
from seal.protocols import FeedbackCollectorProtocol
from seal.exceptions import InsufficientDataError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class SegmentAnalyzer:
    """Query segment analyzer for SEAL.

    Aggregates feedback by query type and detects underperforming segments
    based on success rate thresholds.

    Usage:
        analyzer = SegmentAnalyzer(feedback_collector=collector)
        segments = await analyzer.analyze_segments(window_hours=24)
        underperforming = await analyzer.detect_underperforming(threshold=0.70)
    """

    def __init__(
        self,
        feedback_collector: FeedbackCollectorProtocol,
        min_samples: int = 30,
    ):
        """Initialize SegmentAnalyzer.

        Args:
            feedback_collector: The feedback collector to get data from.
            min_samples: Minimum samples required for statistical significance.
        """
        self._collector = feedback_collector
        self._min_samples = min_samples

    async def analyze_segments(self, window_hours: int = 24) -> list[QuerySegment]:
        """Analyze all query segments within the time window.

        Args:
            window_hours: Number of hours to analyze (default: 24).

        Returns:
            List of QuerySegment objects with aggregated metrics.
        """
        feedback = await self._collector.get_feedback(window_hours=window_hours)

        if not feedback:
            return []

        window_start = datetime.utcnow() - timedelta(hours=window_hours)
        window_end = datetime.utcnow()

        # Group feedback by query type
        segments_data: dict[QueryType, dict] = {}

        for event in feedback:
            query_type = event.query_type or QueryType.FACTUAL  # Default to factual

            if query_type not in segments_data:
                segments_data[query_type] = {
                    "total_count": 0,
                    "thumbs_up_count": 0,
                    "thumbs_down_count": 0,
                    "neutral_count": 0,
                    "total_quality": 0.0,
                    "total_latency": 0.0,
                }

            data = segments_data[query_type]
            data["total_count"] += 1
            data["total_latency"] += event.latency_ms

            # Categorize feedback type
            if event.feedback_type == FeedbackType.THUMBS_UP:
                data["thumbs_up_count"] += 1
            elif event.feedback_type == FeedbackType.THUMBS_DOWN:
                data["thumbs_down_count"] += 1
            else:
                data["neutral_count"] += 1

            # Add quality from reflection tokens if available
            if event.reflection_tokens:
                data["total_quality"] += event.reflection_tokens.utility

        # Convert to QuerySegment objects
        segments = []
        for query_type, data in segments_data.items():
            total = data["total_count"]
            avg_quality = data["total_quality"] / total if total > 0 else 0.0
            avg_latency = data["total_latency"] / total if total > 0 else 0.0

            segment = QuerySegment(
                query_type=query_type,
                total_count=data["total_count"],
                thumbs_up_count=data["thumbs_up_count"],
                thumbs_down_count=data["thumbs_down_count"],
                neutral_count=data["neutral_count"],
                avg_quality=min(avg_quality, 1.0),  # Cap at 1.0
                avg_latency_ms=avg_latency,
                window_start=window_start,
                window_end=window_end,
            )
            segments.append(segment)

        logger.info(
            "Segment analysis complete",
            extra={
                "window_hours": window_hours,
                "segment_count": len(segments),
                "total_feedback": len(feedback),
            },
        )

        return segments

    async def detect_underperforming(
        self,
        threshold: float = 0.70,
        min_samples: int | None = None,
    ) -> list[QuerySegment]:
        """Detect segments with success rate below threshold.

        Requires minimum samples for statistical significance.

        Args:
            threshold: Success rate threshold (default: 0.70 = 70%).
            min_samples: Minimum samples required (default: instance setting).

        Returns:
            List of underperforming QuerySegment objects.
        """
        min_required = min_samples or self._min_samples
        segments = await self.analyze_segments()

        underperforming = []
        for segment in segments:
            # Skip segments with insufficient data
            if segment.total_count < min_required:
                logger.debug(
                    f"Skipping segment {segment.query_type.value}: "
                    f"insufficient data ({segment.total_count} < {min_required})"
                )
                continue

            # Check if success rate is below threshold
            if segment.success_rate < threshold:
                underperforming.append(segment)
                logger.warning(
                    f"Underperforming segment detected",
                    extra={
                        "query_type": segment.query_type.value,
                        "success_rate": segment.success_rate,
                        "threshold": threshold,
                        "sample_count": segment.total_count,
                    },
                )

        return underperforming

    async def get_segment_trends(
        self,
        query_type: QueryType,
        window_hours: int = 168,  # 7 days
        bucket_hours: int = 24,
    ) -> list[dict]:
        """Get success rate trends over time for a segment.

        Args:
            query_type: The query type to analyze.
            window_hours: Total hours to analyze (default: 168 = 7 days).
            bucket_hours: Hours per bucket (default: 24).

        Returns:
            List of dictionaries with timestamp and success_rate.
        """
        trends = []
        now = datetime.utcnow()

        for i in range(0, window_hours, bucket_hours):
            bucket_end = now - timedelta(hours=i)
            bucket_start = bucket_end - timedelta(hours=bucket_hours)

            feedback = await self._collector.get_feedback_by_type(
                query_type.value,
                window_hours=bucket_hours,
            )

            thumbs_up = sum(1 for f in feedback if f.feedback_type == FeedbackType.THUMBS_UP)
            thumbs_down = sum(1 for f in feedback if f.feedback_type == FeedbackType.THUMBS_DOWN)
            total_explicit = thumbs_up + thumbs_down

            success_rate = thumbs_up / total_explicit if total_explicit > 0 else 0.0

            trends.append({
                "timestamp": bucket_start.isoformat(),
                "success_rate": success_rate,
                "sample_count": len(feedback),
            })

        return trends
