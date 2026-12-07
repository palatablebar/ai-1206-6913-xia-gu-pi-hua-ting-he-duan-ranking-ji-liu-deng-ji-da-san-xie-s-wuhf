"""Spillway half-open danger window filtering and navigable hydrology time-decay reranker."""

from __future__ import annotations

import math
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

from .contracts import (
    SpillwayCacheState,
    SpillwayRerankOutcome,
    SpillwayWindowSpec,
    WindowRerankDecision,
)


def parse_utc_timestamp(raw_ts: str) -> datetime:
    """Parse ISO-8601 timestamp with timezone offset or Z suffix into UTC datetime."""
    if not raw_ts or not isinstance(raw_ts, str):
        raise ValueError("timestamp string is required")
    cleaned = raw_ts.strip()
    if cleaned.endswith("Z") or cleaned.endswith("z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError(f"timezone offset required for timestamp: {raw_ts}")
    return dt.astimezone(timezone.utc)


def half_open_contains(start_utc: datetime, end_utc: datetime, point_utc: datetime) -> bool:
    """Return True iff point_utc lies inside the strict half-open interval [start_utc, end_utc)."""
    return start_utc <= point_utc < end_utc


def half_open_overlaps(
    a_start: datetime,
    a_end: datetime,
    b_start: datetime,
    b_end: datetime,
) -> bool:
    """Return True iff half-open intervals [a_start, a_end) and [b_start, b_end) intersect."""
    return a_start < b_end and b_start < a_end


class SpillwayWindowRerankService:
    """Filters upstream reservoir spillway danger windows and applies gauge decay weighting."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[tuple[Any, ...], WindowRerankDecision] = {}
        self._active_policy_hash: str = ""
        self._active_cache_epoch: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0
        self._invalidation_log: list[str] = []

    def invalidate_policy_cache(self, new_policy_hash: str, new_epoch: int) -> int:
        """Clear cached window rerank decisions upon policy hash or epoch transition."""
        with self._lock:
            cleared = len(self._cache)
            self._cache.clear()
            self._active_policy_hash = str(new_policy_hash)
            self._active_cache_epoch = int(new_epoch)
            self._invalidations += 1
            self._invalidation_log.append(f"epoch={new_epoch}:hash={new_policy_hash[:12]}:cleared={cleared}")
            return cleared

    def cache_state(self) -> SpillwayCacheState:
        with self._lock:
            return SpillwayCacheState(
                active_policy_hash=self._active_policy_hash,
                active_cache_epoch=self._active_cache_epoch,
                entry_count=len(self._cache),
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
                history=tuple(self._invalidation_log[-10:]),
            )

    @staticmethod
    def _field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @staticmethod
    def _build_window_spec(
        raw_win: Mapping[str, Any],
        travel_lag_minutes: int,
        safety_buffer_minutes: int,
    ) -> SpillwayWindowSpec:
        win_id = str(raw_win.get("window_id") or "SW-ANON")
        start_utc = parse_utc_timestamp(str(raw_win["release_start"]))
        end_utc = parse_utc_timestamp(str(raw_win["release_end"]))
        if end_utc <= start_utc:
            raise ValueError(f"window {win_id} has non-positive duration")
        lag_delta = timedelta(minutes=max(0, int(travel_lag_minutes)))
        buf_delta = timedelta(minutes=max(0, int(safety_buffer_minutes)))
        eff_start = start_utc + lag_delta
        eff_end = end_utc + lag_delta + buf_delta
        return SpillwayWindowSpec(
            window_id=win_id,
            start_utc=start_utc,
            end_utc=end_utc,
            peak_discharge_cms=float(raw_win.get("peak_discharge_cms", 0.0)),
            reach_effective_start_utc=eff_start,
            reach_effective_end_utc=eff_end,
        )

    def evaluate_reach(
        self,
        reach: Any,
        base_safety_score: float,
        launch_time: str,
        policy_payload: Mapping[str, Any],
        policy_hash: str,
        cache_epoch: int,
        trip_duration_minutes: int = 0,
        apply_travel_lag: bool = True,
    ) -> WindowRerankDecision:
        """Evaluate spillway hazard clearance and gauge decay weight for one reach."""
        reach_id = str(self._field(reach, "reach_id", "0000"))
        river_name = str(self._field(reach, "river_name", f"Reach-{reach_id}"))
        canonical_grade = str(self._field(reach, "canonical_grade", "Class III"))
        grade_level = int(self._field(reach, "grade_level", 3))

        max_age_hours = float(policy_payload.get("max_gauge_age_hours", 18.0))
        half_life_hours = max(0.5, float(policy_payload.get("gauge_half_life_hours", 6.0)))
        buffer_minutes = int(policy_payload.get("spillway_safety_buffer_minutes", 15))
        if not apply_travel_lag:
            buffer_minutes = 0

        cache_key = (
            policy_hash,
            int(cache_epoch),
            reach_id,
            round(float(base_safety_score), 8),
            launch_time.strip(),
            int(trip_duration_minutes),
            bool(apply_travel_lag),
        )
        with self._lock:
            if self._active_policy_hash and self._active_policy_hash != policy_hash:
                self._cache.clear()
                self._active_policy_hash = policy_hash
                self._active_cache_epoch = int(cache_epoch)
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._hits += 1
                return WindowRerankDecision(
                    reach_id=cached.reach_id,
                    river_name=cached.river_name,
                    canonical_grade=cached.canonical_grade,
                    grade_level=cached.grade_level,
                    base_safety_score=cached.base_safety_score,
                    decay_factor=cached.decay_factor,
                    reranked_score=cached.reranked_score,
                    allowed=cached.allowed,
                    exclusion_reason=cached.exclusion_reason,
                    gauge_age_hours=cached.gauge_age_hours,
                    conflicting_window_ids=cached.conflicting_window_ids,
                    policy_hash=cached.policy_hash,
                    cache_epoch=cached.cache_epoch,
                    cache_hit=True,
                )
            self._misses += 1

        try:
            launch_utc = parse_utc_timestamp(launch_time)
        except ValueError:
            return WindowRerankDecision(
                reach_id=reach_id,
                river_name=river_name,
                canonical_grade=canonical_grade,
                grade_level=grade_level,
                base_safety_score=base_safety_score,
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="INVALID_LAUNCH_TIMESTAMP",
                gauge_age_hours=None,
                policy_hash=policy_hash,
                cache_epoch=int(cache_epoch),
            )

        # Check spillway half-open danger windows
        raw_windows = self._field(reach, "spillway_windows", ()) or ()
        travel_lag = int(self._field(reach, "travel_lag_minutes", 0)) if apply_travel_lag else 0
        conflicting: list[str] = []
        for raw_win in raw_windows:
            try:
                spec = self._build_window_spec(raw_win, travel_lag, buffer_minutes)
            except (KeyError, ValueError):
                conflicting.append(str(raw_win.get("window_id", "INVALID-WIN")))
                return WindowRerankDecision(
                    reach_id=reach_id,
                    river_name=river_name,
                    canonical_grade=canonical_grade,
                    grade_level=grade_level,
                    base_safety_score=base_safety_score,
                    decay_factor=0.0,
                    reranked_score=-1.0,
                    allowed=False,
                    exclusion_reason="INVALID_SPILLWAY_WINDOW",
                    gauge_age_hours=None,
                    conflicting_window_ids=tuple(conflicting),
                    policy_hash=policy_hash,
                    cache_epoch=int(cache_epoch),
                )

            if trip_duration_minutes > 0:
                trip_end = launch_utc + timedelta(minutes=int(trip_duration_minutes))
                if half_open_overlaps(
                    launch_utc, trip_end, spec.reach_effective_start_utc, spec.reach_effective_end_utc
                ):
                    conflicting.append(spec.window_id)
            else:
                if half_open_contains(
                    spec.reach_effective_start_utc, spec.reach_effective_end_utc, launch_utc
                ):
                    conflicting.append(spec.window_id)

        if conflicting:
            decision = WindowRerankDecision(
                reach_id=reach_id,
                river_name=river_name,
                canonical_grade=canonical_grade,
                grade_level=grade_level,
                base_safety_score=base_safety_score,
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="SPILLWAY_DANGER_WINDOW",
                gauge_age_hours=None,
                conflicting_window_ids=tuple(conflicting),
                policy_hash=policy_hash,
                cache_epoch=int(cache_epoch),
            )
            with self._lock:
                self._cache[cache_key] = decision
            return decision

        # Check hydrological gauge reading freshness & exponential time-decay weighting
        raw_obs = str(self._field(reach, "gauge_observed_at", "") or "")
        try:
            obs_utc = parse_utc_timestamp(raw_obs)
        except ValueError:
            decision = WindowRerankDecision(
                reach_id=reach_id,
                river_name=river_name,
                canonical_grade=canonical_grade,
                grade_level=grade_level,
                base_safety_score=base_safety_score,
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="MISSING_OR_INVALID_GAUGE_TS",
                gauge_age_hours=None,
                policy_hash=policy_hash,
                cache_epoch=int(cache_epoch),
            )
            with self._lock:
                self._cache[cache_key] = decision
            return decision

        age_hours = (launch_utc - obs_utc).total_seconds() / 3600.0
        if age_hours < -0.5:
            # Allow tiny clock skew <=30m, reject future-dated observations beyond that
            decision = WindowRerankDecision(
                reach_id=reach_id,
                river_name=river_name,
                canonical_grade=canonical_grade,
                grade_level=grade_level,
                base_safety_score=base_safety_score,
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="FUTURE_GAUGE_TIMESTAMP",
                gauge_age_hours=round(age_hours, 4),
                policy_hash=policy_hash,
                cache_epoch=int(cache_epoch),
            )
            with self._lock:
                self._cache[cache_key] = decision
            return decision

        effective_age = max(0.0, age_hours)
        if effective_age > max_age_hours:
            decision = WindowRerankDecision(
                reach_id=reach_id,
                river_name=river_name,
                canonical_grade=canonical_grade,
                grade_level=grade_level,
                base_safety_score=base_safety_score,
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="GAUGE_OBSERVATION_STALE",
                gauge_age_hours=round(effective_age, 4),
                policy_hash=policy_hash,
                cache_epoch=int(cache_epoch),
            )
            with self._lock:
                self._cache[cache_key] = decision
            return decision

        decay_factor = math.pow(0.5, effective_age / half_life_hours)
        # Blend base safety score with fresh-gauge multiplier (preserving positive rank order)
        reranked = base_safety_score * (0.65 + 0.35 * decay_factor)

        decision = WindowRerankDecision(
            reach_id=reach_id,
            river_name=river_name,
            canonical_grade=canonical_grade,
            grade_level=grade_level,
            base_safety_score=base_safety_score,
            decay_factor=decay_factor,
            reranked_score=reranked,
            allowed=True,
            exclusion_reason="NAVIGABLE_CLEAR",
            gauge_age_hours=round(effective_age, 4),
            policy_hash=policy_hash,
            cache_epoch=int(cache_epoch),
        )
        with self._lock:
            if not self._active_policy_hash:
                self._active_policy_hash = policy_hash
                self._active_cache_epoch = int(cache_epoch)
            self._cache[cache_key] = decision
        return decision

    def rerank_candidates(
        self,
        candidates: Iterable[tuple[Any, float]],
        launch_time: str,
        policy_payload: Mapping[str, Any],
        policy_hash: str,
        cache_epoch: int,
        trip_duration_minutes: int = 0,
        apply_travel_lag: bool = True,
    ) -> SpillwayRerankOutcome:
        """Filter spillway danger windows and sort remaining navigable reaches by decayed score."""
        decisions: list[WindowRerankDecision] = []
        navigable: list[WindowRerankDecision] = []
        excluded: list[str] = []

        for reach, base_score in candidates:
            dec = self.evaluate_reach(
                reach=reach,
                base_safety_score=base_score,
                launch_time=launch_time,
                policy_payload=policy_payload,
                policy_hash=policy_hash,
                cache_epoch=cache_epoch,
                trip_duration_minutes=trip_duration_minutes,
                apply_travel_lag=apply_travel_lag,
            )
            decisions.append(dec)
            if dec.allowed:
                navigable.append(dec)
            else:
                excluded.append(dec.reach_id)

        navigable.sort(key=lambda d: (-d.reranked_score, d.reach_id))
        try:
            launch_iso = parse_utc_timestamp(launch_time).isoformat()
        except ValueError:
            launch_iso = launch_time

        return SpillwayRerankOutcome(
            launch_utc=launch_iso,
            policy_hash=policy_hash,
            cache_epoch=int(cache_epoch),
            decisions=tuple(decisions),
            navigable_decisions=tuple(navigable),
            excluded_ids=tuple(excluded),
        )
