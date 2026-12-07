"""Upstream reservoir spillway half-open window guard and navigable hydrology reranker."""

from .contracts import (
    AdvisoryIngestResult,
    SpillwayAdvisory,
    SpillwayAdvisoryWindow,
    SpillwayCacheState,
    SpillwayRerankOutcome,
    SpillwayWindowSpec,
    WindowRerankDecision,
)
from .service import (
    StaleSpillwayAdvisoryError,
    SpillwayWindowRerankService,
    half_open_contains,
    half_open_overlaps,
    parse_utc_timestamp,
)

__all__ = [
    "AdvisoryIngestResult",
    "SpillwayAdvisory",
    "SpillwayAdvisoryWindow",
    "SpillwayCacheState",
    "SpillwayRerankOutcome",
    "SpillwayWindowSpec",
    "WindowRerankDecision",
    "StaleSpillwayAdvisoryError",
    "SpillwayWindowRerankService",
    "parse_utc_timestamp",
    "half_open_contains",
    "half_open_overlaps",
]
