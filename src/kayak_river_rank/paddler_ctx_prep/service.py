"""Service for parsing rapid grades, preserving string IDs, and sanitizing hydrological observations."""

from __future__ import annotations

import math
import re
from typing import Any

from .contracts import (
    DEFAULT_REACH_BASELINES,
    GRADE_ORDER,
    SENTINEL_STRINGS,
    CleaningNotice,
    PrepBatchResult,
    PreparedPaddlerRequest,
    PreparedReachCandidate,
)

_ROMAN_TO_LEVEL: dict[str, int] = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
}

_LEVEL_TO_CANONICAL: dict[int, str] = {v: k for k, v in GRADE_ORDER.items()}

_GRADE_PATTERN = re.compile(
    r"^\s*(?:class\s*)?(?P<token>vi|iv|v|iii|ii|i|[1-6](?:\.\d+)?)\s*(?P<mod>[+-]?)\s*$",
    re.IGNORECASE,
)


def preserve_identifier(raw_value: Any, fallback: str) -> str:
    """Convert identifier to trimmed string without stripping leading zeros."""
    if raw_value is None:
        return fallback
    text = str(raw_value).strip()
    if text.lower() in SENTINEL_STRINGS:
        return fallback
    return text


def parse_rapid_grade(raw_grade: Any) -> tuple[str | None, int | None, str]:
    """Parse flexible rapid grade labels such as 'III+', 'class 4', or 'Class II'."""
    if raw_grade is None:
        return None, None, ""
    text = str(raw_grade).strip()
    match = _GRADE_PATTERN.match(text)
    if not match:
        return None, None, ""
    token = match.group("token").lower()
    modifier = match.group("mod") or ""
    if token in _ROMAN_TO_LEVEL:
        level = _ROMAN_TO_LEVEL[token]
    else:
        try:
            numeric = float(token)
        except ValueError:
            return None, None, ""
        level = int(round(numeric))
    if level < 2 or level > 5:
        clamped = min(max(level, 2), 5)
        canonical = _LEVEL_TO_CANONICAL[clamped]
        return canonical, clamped, modifier
    return _LEVEL_TO_CANONICAL[level], level, modifier


def sanitize_numeric_field(
    target_id: str,
    field_name: str,
    raw_value: Any,
    fallback: float,
    min_value: float,
    max_value: float,
    notices: list[CleaningNotice],
) -> tuple[float, bool]:
    """Validate and sanitize a hydrological metric, falling back on sentinel or extreme values."""
    if raw_value is None:
        notices.append(
            CleaningNotice(target_id, field_name, raw_value, fallback, "SENTINEL_REPLACED", "missing value")
        )
        return fallback, True
    if isinstance(raw_value, bool):
        notices.append(
            CleaningNotice(target_id, field_name, raw_value, fallback, "SENTINEL_REPLACED", "boolean invalid")
        )
        return fallback, True
    if isinstance(raw_value, str):
        stripped = raw_value.strip().lower()
        if stripped in SENTINEL_STRINGS:
            notices.append(
                CleaningNotice(
                    target_id, field_name, raw_value, fallback, "SENTINEL_REPLACED", "sentinel string"
                )
            )
            return fallback, True
        try:
            parsed = float(stripped)
        except ValueError:
            notices.append(
                CleaningNotice(
                    target_id, field_name, raw_value, fallback, "SENTINEL_REPLACED", "unparseable string"
                )
            )
            return fallback, True
    else:
        try:
            parsed = float(raw_value)
        except (TypeError, ValueError):
            notices.append(
                CleaningNotice(
                    target_id, field_name, raw_value, fallback, "SENTINEL_REPLACED", "non-numeric type"
                )
            )
            return fallback, True

    if not math.isfinite(parsed) or parsed in (-999.0, -9999.0, 9999.0):
        notices.append(
            CleaningNotice(
                target_id, field_name, raw_value, fallback, "SENTINEL_REPLACED", "sentinel numeric marker"
            )
        )
        return fallback, True

    if parsed < min_value or parsed > max_value:
        clamped = min(max(parsed, min_value), max_value)
        notices.append(
            CleaningNotice(
                target_id,
                field_name,
                raw_value,
                clamped,
                "OUT_OF_RANGE_CLAMPED",
                f"clamped to [{min_value}, {max_value}]",
            )
        )
        return clamped, False

    return parsed, False


class PaddlerContextPrepService:
    """Prepares paddler dispatch requests and cleans canyon reach hydrology candidates."""

    def __init__(self, allow_step_up: int = 0) -> None:
        self.allow_step_up = max(0, int(allow_step_up))

    def prepare_request(self, raw_request: dict[str, Any]) -> PreparedPaddlerRequest:
        notices: list[CleaningNotice] = []
        request_id = preserve_identifier(raw_request.get("request_id"), "REQ-ANON-0001")
        paddler_id = preserve_identifier(raw_request.get("paddler_id"), "00000")
        canonical, level, _ = parse_rapid_grade(raw_request.get("skill_grade"))

        if canonical is None or level is None:
            notices.append(
                CleaningNotice(
                    request_id,
                    "skill_grade",
                    raw_request.get("skill_grade"),
                    "Class II",
                    "INVALID_SKILL_TIER",
                    "unrecognized paddler certification grade",
                )
            )
            return PreparedPaddlerRequest(
                request_id=request_id,
                paddler_id=paddler_id,
                canonical_skill_grade="Class II",
                skill_level=2,
                launch_time_raw=str(raw_request.get("launch_time") or "").strip(),
                top_k=max(1, min(int(raw_request.get("top_k") or 5), 20)),
                preferred_discharge_cms=DEFAULT_REACH_BASELINES["discharge_cms"],
                is_valid=False,
                rejection_reason="INVALID_SKILL_GRADE",
                notices=tuple(notices),
            )

        pref_cms, _ = sanitize_numeric_field(
            request_id,
            "preferred_discharge_cms",
            raw_request.get("preferred_discharge_cms"),
            DEFAULT_REACH_BASELINES["discharge_cms"],
            5.0,
            5000.0,
            notices,
        )

        raw_top_k = raw_request.get("top_k", 5)
        try:
            parsed_top_k = int(raw_top_k)
        except (TypeError, ValueError):
            parsed_top_k = 5
            notices.append(
                CleaningNotice(request_id, "top_k", raw_top_k, 5, "SENTINEL_REPLACED", "invalid top_k")
            )
        bounded_top_k = max(1, min(parsed_top_k, 25))
        if bounded_top_k != parsed_top_k:
            notices.append(
                CleaningNotice(
                    request_id, "top_k", parsed_top_k, bounded_top_k, "OUT_OF_RANGE_CLAMPED", "bounded top_k"
                )
            )

        launch_time_raw = str(raw_request.get("launch_time") or "").strip()
        is_valid = bool(launch_time_raw)
        reason = None if is_valid else "MISSING_LAUNCH_TIME"

        return PreparedPaddlerRequest(
            request_id=request_id,
            paddler_id=paddler_id,
            canonical_skill_grade=canonical,
            skill_level=level,
            launch_time_raw=launch_time_raw,
            top_k=bounded_top_k,
            preferred_discharge_cms=pref_cms,
            is_valid=is_valid,
            rejection_reason=reason,
            notices=tuple(notices),
        )

    def prepare_reach(
        self, raw_reach: dict[str, Any], paddler_skill_level: int
    ) -> PreparedReachCandidate:
        notices: list[CleaningNotice] = []
        reach_id = preserve_identifier(raw_reach.get("reach_id"), "0000")
        gauge_id = preserve_identifier(raw_reach.get("gauge_id"), "0000")
        river_name = str(raw_reach.get("river_name") or f"Reach-{reach_id}").strip()

        canonical, level, mod = parse_rapid_grade(raw_reach.get("rapid_grade"))
        if canonical is None or level is None:
            canonical, level, mod = "Class III", 3, ""
            notices.append(
                CleaningNotice(
                    reach_id,
                    "rapid_grade",
                    raw_reach.get("rapid_grade"),
                    canonical,
                    "SENTINEL_REPLACED",
                    "fallback rapid grade applied",
                )
            )

        sentinel_count = 0
        drop, s1 = sanitize_numeric_field(
            reach_id, "drop_m_per_km", raw_reach.get("drop_m_per_km"), 16.0, 0.5, 300.0, notices
        )
        vel, s2 = sanitize_numeric_field(
            reach_id, "flow_velocity_mps", raw_reach.get("flow_velocity_mps"), 3.2, 0.2, 30.0, notices
        )
        disch, s3 = sanitize_numeric_field(
            reach_id, "discharge_cms", raw_reach.get("discharge_cms"), 60.0, 1.0, 5000.0, notices
        )
        opt_disch, s4 = sanitize_numeric_field(
            reach_id,
            "optimal_discharge_cms",
            raw_reach.get("optimal_discharge_cms"),
            disch,
            1.0,
            5000.0,
            notices,
        )
        temp, s5 = sanitize_numeric_field(
            reach_id, "water_temp_c", raw_reach.get("water_temp_c"), 12.0, -2.0, 40.0, notices
        )
        eddy, s6 = sanitize_numeric_field(
            reach_id, "eddy_density", raw_reach.get("eddy_density"), 3.0, 0.0, 20.0, notices
        )
        clarity, s7 = sanitize_numeric_field(
            reach_id, "line_clarity_score", raw_reach.get("line_clarity_score"), 0.75, 0.0, 1.0, notices
        )
        rescue, s8 = sanitize_numeric_field(
            reach_id, "rescue_access_score", raw_reach.get("rescue_access_score"), 0.75, 0.0, 1.0, notices
        )
        lag_float, s9 = sanitize_numeric_field(
            reach_id, "travel_lag_minutes", raw_reach.get("travel_lag_minutes"), 15.0, 0.0, 720.0, notices
        )
        sentinel_count = sum(int(flag) for flag in (s1, s2, s3, s4, s5, s6, s7, s8, s9))

        skill_gap = level - paddler_skill_level
        skill_compatible = skill_gap <= self.allow_step_up
        if not skill_compatible:
            notices.append(
                CleaningNotice(
                    reach_id,
                    "rapid_grade",
                    canonical,
                    paddler_skill_level,
                    "SKILL_REJECTED",
                    f"reach grade {canonical} exceeds paddler tier {paddler_skill_level}",
                )
            )

        windows_raw = raw_reach.get("spillway_windows") or []
        windows = tuple(dict(w) for w in windows_raw if isinstance(w, dict))

        return PreparedReachCandidate(
            reach_id=reach_id,
            river_name=river_name,
            gauge_id=gauge_id,
            canonical_grade=canonical,
            grade_level=level,
            grade_modifier=mod,
            drop_m_per_km=drop,
            flow_velocity_mps=vel,
            discharge_cms=disch,
            optimal_discharge_cms=opt_disch,
            water_temp_c=temp,
            eddy_density=eddy,
            line_clarity_score=clarity,
            rescue_access_score=rescue,
            gauge_observed_at=str(raw_reach.get("gauge_observed_at") or "").strip(),
            spillway_dam_id=str(raw_reach.get("spillway_dam_id") or "DAM-UNKNOWN").strip(),
            travel_lag_minutes=int(round(lag_float)),
            spillway_windows=windows,
            skill_compatible=skill_compatible,
            skill_gap=skill_gap,
            sentinel_fallback_count=sentinel_count,
            notices=tuple(notices),
        )

    def prepare_batch(
        self, raw_request: dict[str, Any], raw_reaches: list[dict[str, Any]]
    ) -> PrepBatchResult:
        req = self.prepare_request(raw_request)
        prepared = [self.prepare_reach(item, req.skill_level) for item in raw_reaches]
        compatible = [item for item in prepared if item.skill_compatible]
        rejected = [item.reach_id for item in prepared if not item.skill_compatible]
        total_sentinels = sum(item.sentinel_fallback_count for item in prepared) + sum(
            1 for n in req.notices if n.action_code == "SENTINEL_REPLACED"
        )
        return PrepBatchResult(
            request=req,
            candidates=tuple(prepared),
            compatible_candidates=tuple(compatible),
            rejected_for_skill=tuple(rejected),
            total_sentinel_replacements=total_sentinels,
        )
