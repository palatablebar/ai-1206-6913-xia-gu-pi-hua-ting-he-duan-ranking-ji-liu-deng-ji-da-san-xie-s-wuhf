"""Data contracts for spillway danger half-open windows and navigable hydrology reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class SpillwayWindowSpec:
    """Normalized UTC half-open spillway release window [start_utc, end_utc).

    The effective reach-level danger interval additionally bakes in the flood-wave
    travel lag, a leading pre-peak buffer (strong peaks close the reach earlier) and
    a trailing safety buffer (observation uncertainty / unsteady rising limb):

        effective_start = start_utc + travel_lag - leading_buffer
        effective_end   = end_utc   + travel_lag + trailing_buffer
    """

    window_id: str
    start_utc: datetime
    end_utc: datetime
    peak_discharge_cms: float
    reach_effective_start_utc: datetime
    reach_effective_end_utc: datetime
    travel_lag_minutes: int = 0
    leading_buffer_minutes: int = 0
    trailing_buffer_minutes: int = 0
    advisory_sequence: int | None = None


@dataclass(frozen=True)
class WindowRerankDecision:
    """Per-reach spillway clearance and hydrology time-decay reranking outcome.

    ``safety_margin_minutes`` is the signed clearance of the launch/trip interval to
    the tightest effective danger window: a negative value means the reach is inside
    (or overlaps) a risk window and must be excluded; a non-negative value is the
    spare time before the nearest blocking edge. ``None`` means no upstream window
    applies to this reach (unbounded clearance).
    """

    reach_id: str
    river_name: str
    canonical_grade: str
    grade_level: int
    base_safety_score: float
    decay_factor: float
    reranked_score: float
    allowed: bool
    exclusion_reason: str
    gauge_age_hours: float | None
    conflicting_window_ids: tuple[str, ...] = field(default_factory=tuple)
    policy_hash: str = ""
    cache_epoch: int = 0
    cache_hit: bool = False
    safety_margin_minutes: float | None = None
    tightest_window_id: str | None = None
    applied_leading_buffer_minutes: int | None = None
    applied_trailing_buffer_minutes: int | None = None
    advisory_dam_id: str | None = None
    advisory_sequence: int | None = None


@dataclass(frozen=True)
class SpillwayRerankOutcome:
    """Aggregate reranking output separating safe navigable reaches from excluded ones."""

    launch_utc: str
    policy_hash: str
    cache_epoch: int
    decisions: tuple[WindowRerankDecision, ...]
    navigable_decisions: tuple[WindowRerankDecision, ...]
    excluded_ids: tuple[str, ...]
    advisory_epoch: int = 0


@dataclass(frozen=True)
class SpillwayCacheState:
    """Cache diagnostic snapshot for spillway window reranker."""

    active_policy_hash: str
    active_cache_epoch: int
    entry_count: int
    hits: int
    misses: int
    invalidations: int
    history: tuple[str, ...] = field(default_factory=tuple)
    advisory_epoch: int = 0
    active_advisory_count: int = 0
    stale_advisory_rejections: int = 0


@dataclass(frozen=True)
class SpillwayAdvisoryWindow:
    """One release window carried by an upstream dam spillway advisory."""

    window_id: str
    release_start: datetime
    release_end: datetime
    peak_discharge_cms: float


@dataclass(frozen=True)
class SpillwayAdvisory:
    """Versioned upstream dam spillway advisory normalized to UTC.

    ``advisory_sequence`` is the dam-publisher monotonic edition number. A newly
    arriving advisory may only replace the stored one when its sequence is strictly
    greater; out-of-order arrivals are rejected and never overwrite a newer edition.
    """

    dam_id: str
    advisory_sequence: int
    issued_at: datetime
    source: str
    windows: tuple[SpillwayAdvisoryWindow, ...]


@dataclass(frozen=True)
class AdvisoryIngestResult:
    """Result of attempting to ingest one upstream spillway advisory."""

    accepted: bool
    dam_id: str
    advisory_sequence: int
    active_sequence: int
    advisory_epoch: int
    cleared_cache_entries: int
    window_count: int
    reason: str
