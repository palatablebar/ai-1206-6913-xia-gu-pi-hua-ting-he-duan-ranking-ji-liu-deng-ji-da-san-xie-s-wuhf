"""Data contracts for paddler skill parsing and reach hydrological input cleaning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CANONICAL_GRADES: tuple[str, ...] = ("Class II", "Class III", "Class IV", "Class V")

GRADE_ORDER: dict[str, int] = {
    "Class II": 2,
    "Class III": 3,
    "Class IV": 4,
    "Class V": 5,
}

SENTINEL_STRINGS: frozenset[str] = frozenset(
    {"", "n/a", "na", "null", "none", "nan", "inf", "-inf", "--", "unknown", "-999", "-9999"}
)

DEFAULT_REACH_BASELINES: dict[str, float] = {
    "drop_m_per_km": 16.0,
    "flow_velocity_mps": 3.2,
    "discharge_cms": 60.0,
    "optimal_discharge_cms": 60.0,
    "water_temp_c": 12.0,
    "eddy_density": 3.0,
    "line_clarity_score": 0.75,
    "rescue_access_score": 0.75,
    "travel_lag_minutes": 15.0,
}


@dataclass(frozen=True)
class CleaningNotice:
    """Audit note for a single field normalization or sentinel fallback action."""

    target_id: str
    field_name: str
    raw_value: Any
    resolved_value: Any
    action_code: str
    detail: str


@dataclass(frozen=True)
class PreparedPaddlerRequest:
    """Sanitized paddler dispatch request preserving leading-zero identifiers."""

    request_id: str
    paddler_id: str
    canonical_skill_grade: str
    skill_level: int
    launch_time_raw: str
    top_k: int
    preferred_discharge_cms: float
    is_valid: bool
    rejection_reason: str | None = None
    notices: tuple[CleaningNotice, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PreparedReachCandidate:
    """Sanitized canyon reach hydrological snapshot ready for feature scaling."""

    reach_id: str
    river_name: str
    gauge_id: str
    canonical_grade: str
    grade_level: int
    grade_modifier: str
    drop_m_per_km: float
    flow_velocity_mps: float
    discharge_cms: float
    optimal_discharge_cms: float
    water_temp_c: float
    eddy_density: float
    line_clarity_score: float
    rescue_access_score: float
    gauge_observed_at: str
    spillway_dam_id: str
    travel_lag_minutes: int
    spillway_windows: tuple[dict[str, Any], ...]
    skill_compatible: bool
    skill_gap: int
    sentinel_fallback_count: int
    notices: tuple[CleaningNotice, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PrepBatchResult:
    """Output of preparing a paddler request alongside candidate canyon reaches."""

    request: PreparedPaddlerRequest
    candidates: tuple[PreparedReachCandidate, ...]
    compatible_candidates: tuple[PreparedReachCandidate, ...]
    rejected_for_skill: tuple[str, ...]
    total_sentinel_replacements: int
