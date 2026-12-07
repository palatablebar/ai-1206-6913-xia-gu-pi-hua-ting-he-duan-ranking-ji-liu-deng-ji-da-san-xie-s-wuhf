"""Spillway half-open danger window filtering and navigable hydrology time-decay reranker.

Design notes
------------
* Every upstream release timestamp is normalized to UTC; danger intervals use the
  strict half-open convention ``[effective_start, effective_end)`` so the release
  end edge is navigable while the start edge is not.
* The safety buffer is *dynamic* rather than a fixed constant. It combines the
  advisory peak discharge (strong flood peaks close the reach earlier), the gauge
  observation age (older observations widen the buffer because forecast arrival is
  less certain) and the measured rising limb (observed discharge already climbing
  toward the optimal band widens the trailing cushion). A leading buffer only exists
  for strong peaks, satisfying "strong peaks seal the reach before small releases".
* Versioned dam advisories are accepted under strict monotonic sequence ordering:
  an out-of-order (stale) advisory can never overwrite a newer edition, and every
  accepted advisory immediately invalidates cached decisions via an advisory epoch.
"""

from __future__ import annotations

import math
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, TYPE_CHECKING

from .contracts import (
    AdvisoryIngestResult,
    SpillwayAdvisory,
    SpillwayAdvisoryWindow,
    SpillwayCacheState,
    SpillwayRerankOutcome,
    SpillwayWindowSpec,
    WindowRerankDecision,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids any import cycle
    from kayak_river_rank.wal_db import RiverRankWalDB


class StaleSpillwayAdvisoryError(ValueError):
    """Raised when an out-of-order advisory attempts to supersede a newer edition."""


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


def signed_minutes(later_utc: datetime, earlier_utc: datetime) -> float:
    """Signed delta in minutes rounded to a clean zero (avoids JSON ``-0.0``)."""
    value = round((later_utc - earlier_utc).total_seconds() / 60.0, 4)
    return 0.0 if value == 0.0 else value


class SpillwayWindowRerankService:
    """Filters upstream reservoir spillway danger windows and applies gauge decay weighting."""

    def __init__(self, db: "RiverRankWalDB | None" = None) -> None:
        self._lock = threading.RLock()
        self._cache: dict[tuple[Any, ...], WindowRerankDecision] = {}
        self._active_policy_hash: str = ""
        self._active_cache_epoch: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0
        self._invalidation_log: list[str] = []
        # dam_id -> latest accepted advisory (monotonic sequence enforced)
        self._advisories: dict[str, SpillwayAdvisory] = {}
        self._advisory_epoch: int = 0
        self._stale_advisory_rejections: int = 0
        self._db = db
        if self._db is not None:
            self._hydrate_from_storage()

    def _hydrate_from_storage(self) -> None:
        """Load durable dam advisories and resume the persisted advisory epoch."""
        assert self._db is not None
        for raw in self._db.list_spillway_advisories():
            windows = tuple(
                SpillwayAdvisoryWindow(
                    window_id=str(win["window_id"]),
                    release_start=parse_utc_timestamp(str(win["release_start"])),
                    release_end=parse_utc_timestamp(str(win["release_end"])),
                    peak_discharge_cms=float(win.get("peak_discharge_cms", 0.0)),
                )
                for win in raw["windows"]
            )
            self._advisories[raw["dam_id"]] = SpillwayAdvisory(
                dam_id=str(raw["dam_id"]),
                advisory_sequence=int(raw["advisory_sequence"]),
                issued_at=parse_utc_timestamp(str(raw["issued_at"])),
                source=str(raw["source"]),
                windows=windows,
            )
        self._advisory_epoch = int(self._db.get_spillway_advisory_epoch())

    # ------------------------------------------------------------------ cache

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
                advisory_epoch=self._advisory_epoch,
                active_advisory_count=len(self._advisories),
                stale_advisory_rejections=self._stale_advisory_rejections,
            )

    # ------------------------------------------------------------- advisories

    @property
    def advisory_epoch(self) -> int:
        with self._lock:
            return self._advisory_epoch

    def get_advisory(self, dam_id: str) -> SpillwayAdvisory | None:
        with self._lock:
            return self._advisories.get(str(dam_id))

    def active_advisories(self) -> tuple[SpillwayAdvisory, ...]:
        with self._lock:
            return tuple(self._advisories.values())

    def ingest_advisory(self, payload: Mapping[str, Any]) -> AdvisoryIngestResult:
        """Ingest a versioned upstream dam advisory with monotonic sequence protection.

        An advisory whose ``advisory_sequence`` is lower than (or, when
        ``allow_same_sequence`` is false, equal to) the active sequence for its dam
        is rejected as out-of-order and never mutates stored state. An accepted
        advisory immediately clears every cached decision and bumps the advisory
        epoch so all prior rerank results become stale.
        """
        dam_id = str(payload.get("dam_id") or "").strip()
        if not dam_id:
            raise ValueError("advisory dam_id is required")
        try:
            sequence = int(payload["advisory_sequence"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("advisory_sequence must be an integer") from exc
        if sequence < 0:
            raise ValueError("advisory_sequence must be non-negative")
        issued_at = parse_utc_timestamp(str(payload.get("issued_at") or ""))

        raw_windows = payload.get("windows") or ()
        if not isinstance(raw_windows, Iterable) or isinstance(raw_windows, (str, bytes)):
            raise ValueError("advisory windows must be a list")
        windows: list[SpillwayAdvisoryWindow] = []
        for raw_win in raw_windows:
            win_id = str(raw_win.get("window_id") or f"{dam_id}-WIN-{len(windows) + 1}")
            start_utc = parse_utc_timestamp(str(raw_win["release_start"]))
            end_utc = parse_utc_timestamp(str(raw_win["release_end"]))
            if end_utc <= start_utc:
                raise ValueError(f"advisory window {win_id} has non-positive duration")
            windows.append(
                SpillwayAdvisoryWindow(
                    window_id=win_id,
                    release_start=start_utc,
                    release_end=end_utc,
                    peak_discharge_cms=float(raw_win.get("peak_discharge_cms", 0.0)),
                )
            )

        allow_same = bool(payload.get("allow_same_sequence", False))
        with self._lock:
            current = self._advisories.get(dam_id)
            if current is not None:
                if sequence < current.advisory_sequence:
                    self._stale_advisory_rejections += 1
                    raise StaleSpillwayAdvisoryError(
                        f"out-of-order advisory for dam {dam_id}: seq {sequence} < active "
                        f"{current.advisory_sequence}"
                    )
                if sequence == current.advisory_sequence and not allow_same:
                    self._stale_advisory_rejections += 1
                    raise StaleSpillwayAdvisoryError(
                        f"duplicate advisory sequence {sequence} for dam {dam_id}"
                    )

            serializable_windows = [
                {
                    "window_id": win.window_id,
                    "release_start": win.release_start.isoformat(),
                    "release_end": win.release_end.isoformat(),
                    "peak_discharge_cms": win.peak_discharge_cms,
                }
                for win in windows
            ]
            if self._db is not None:
                # Durable monotonic guard under BEGIN IMMEDIATE; cross-process stale
                # writers are rejected inside SQLite before any local state changes.
                try:
                    persisted = self._db.upsert_spillway_advisory(
                        dam_id=dam_id,
                        advisory_sequence=sequence,
                        issued_at=issued_at.isoformat(),
                        source=str(payload.get("source") or "upstream-dam"),
                        windows=serializable_windows,
                        allow_same_sequence=allow_same,
                    )
                except Exception as exc:
                    self._stale_advisory_rejections += 1
                    raise StaleSpillwayAdvisoryError(str(exc)) from exc
                persisted_epoch = int(persisted["advisory_epoch"])
            else:
                persisted_epoch = None

            advisory = SpillwayAdvisory(
                dam_id=dam_id,
                advisory_sequence=sequence,
                issued_at=issued_at,
                source=str(payload.get("source") or "upstream-dam"),
                windows=tuple(windows),
            )
            self._advisories[dam_id] = advisory
            cleared = len(self._cache)
            self._cache.clear()
            if persisted_epoch is not None:
                self._advisory_epoch = persisted_epoch
            else:
                self._advisory_epoch += 1
            self._invalidations += 1
            self._invalidation_log.append(
                f"advisory-epoch={self._advisory_epoch}:dam={dam_id}:seq={sequence}:cleared={cleared}"
            )
            return AdvisoryIngestResult(
                accepted=True,
                dam_id=dam_id,
                advisory_sequence=sequence,
                active_sequence=sequence,
                advisory_epoch=self._advisory_epoch,
                cleared_cache_entries=cleared,
                window_count=len(windows),
                reason="ADVISORY_APPLIED",
            )

    # ------------------------------------------------------------- internals

    @staticmethod
    def _field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @staticmethod
    def _policy_float(policy_payload: Mapping[str, Any], key: str, default: float) -> float:
        try:
            return float(policy_payload.get(key, default))
        except (TypeError, ValueError):
            return default

    def _dynamic_buffer_minutes(
        self,
        peak_discharge_cms: float,
        gauge_age_hours: float,
        measured_discharge_cms: float,
        optimal_discharge_cms: float,
        policy_payload: Mapping[str, Any],
    ) -> tuple[int, int]:
        """Return ``(leading_buffer, trailing_buffer)`` in whole minutes.

        Trailing buffer = base + peak-strength term + observation-age term +
        measured rising-limb term, clamped to ``[min, max]``. The leading buffer is
        driven only by the peak strength so strong flood peaks seal the reach
        earlier than small releases; a small release never gets a leading buffer.
        """
        base = max(0.0, self._policy_float(policy_payload, "spillway_safety_buffer_minutes", 15.0))
        min_buf = max(0.0, self._policy_float(policy_payload, "spillway_buffer_min_minutes", 5.0))
        max_buf = max(min_buf, self._policy_float(policy_payload, "spillway_buffer_max_minutes", 90.0))
        peak_ref = max(1.0, self._policy_float(policy_payload, "spillway_strong_peak_cms", 400.0))
        peak_coef = max(0.0, self._policy_float(policy_payload, "spillway_peak_buffer_coef", 20.0))
        age_coef = max(0.0, self._policy_float(policy_payload, "spillway_gauge_age_buffer_coef", 0.5))
        rise_coef = max(0.0, self._policy_float(policy_payload, "spillway_rising_limb_buffer_coef", 10.0))

        peak_ratio = max(0.0, float(peak_discharge_cms)) / peak_ref
        age_hours = max(0.0, float(gauge_age_hours))

        rising_ratio = 0.0
        optimal = float(optimal_discharge_cms)
        measured = float(measured_discharge_cms)
        if optimal > 0.0 and measured > 0.0:
            # Fraction of the navigable headroom already consumed by measured flow.
            rising_ratio = max(0.0, min(1.0, (measured / optimal) - 1.0))

        trailing = base + peak_coef * peak_ratio + age_coef * age_hours + rise_coef * rising_ratio
        trailing = max(min_buf, min(max_buf, trailing))

        # Only strong peaks (ratio above the strong-peak reference) close early.
        leading = max(0.0, peak_coef * (peak_ratio - 1.0))
        leading = min(max_buf, leading)
        return int(round(leading)), int(round(trailing))

    def _build_window_spec(
        self,
        raw_win: Mapping[str, Any],
        travel_lag_minutes: int,
        leading_buffer: int,
        trailing_buffer: int,
        advisory_sequence: int | None,
    ) -> SpillwayWindowSpec:
        win_id = str(raw_win.get("window_id") or "SW-ANON")
        start_utc = parse_utc_timestamp(str(raw_win["release_start"]))
        end_utc = parse_utc_timestamp(str(raw_win["release_end"]))
        if end_utc <= start_utc:
            raise ValueError(f"window {win_id} has non-positive duration")
        lag_delta = timedelta(minutes=max(0, int(travel_lag_minutes)))
        lead_delta = timedelta(minutes=max(0, int(leading_buffer)))
        trail_delta = timedelta(minutes=max(0, int(trailing_buffer)))
        return SpillwayWindowSpec(
            window_id=win_id,
            start_utc=start_utc,
            end_utc=end_utc,
            peak_discharge_cms=float(raw_win.get("peak_discharge_cms", 0.0)),
            reach_effective_start_utc=start_utc + lag_delta - lead_delta,
            reach_effective_end_utc=end_utc + lag_delta + trail_delta,
            travel_lag_minutes=max(0, int(travel_lag_minutes)),
            leading_buffer_minutes=max(0, int(leading_buffer)),
            trailing_buffer_minutes=max(0, int(trailing_buffer)),
            advisory_sequence=advisory_sequence,
        )

    def _resolve_windows(
        self, reach: Any
    ) -> tuple[list[Mapping[str, Any]], str | None, int | None]:
        """Pick the effective window list: a newer dam advisory supersedes embedded windows."""
        dam_id = str(self._field(reach, "spillway_dam_id", "") or "")
        advisory = self._advisories.get(dam_id) if dam_id else None
        if advisory is not None:
            advisory_windows = [
                {
                    "window_id": win.window_id,
                    "release_start": win.release_start.isoformat(),
                    "release_end": win.release_end.isoformat(),
                    "peak_discharge_cms": win.peak_discharge_cms,
                }
                for win in advisory.windows
            ]
            return advisory_windows, dam_id, advisory.advisory_sequence
        return list(self._field(reach, "spillway_windows", ()) or ()), None, None

    @staticmethod
    def _window_margin_minutes(
        spec: SpillwayWindowSpec,
        launch_utc: datetime,
        trip_end_utc: datetime | None,
    ) -> float:
        """Signed clearance between a trip interval and one effective danger window.

        Negative => the trip interval intersects the window (excluded).
        Non-negative => spare minutes to the nearest blocking edge.
        """
        eff_start = spec.reach_effective_start_utc
        eff_end = spec.reach_effective_end_utc
        if trip_end_utc is not None and half_open_overlaps(
            launch_utc, trip_end_utc, eff_start, eff_end
        ):
            # Magnitude of the overlap in minutes (most negative => deepest incursion).
            overlap_end = min(trip_end_utc, eff_end)
            overlap_start = max(launch_utc, eff_start)
            return signed_minutes(overlap_start, overlap_end)
        if trip_end_utc is None and half_open_contains(eff_start, eff_end, launch_utc):
            # Remaining time until the window closes, negated to signal an incursion.
            return signed_minutes(launch_utc, eff_end)
        # No overlap: distance to the nearest edge of the danger window.
        if trip_end_utc is not None and trip_end_utc <= eff_start:
            return signed_minutes(eff_start, trip_end_utc)
        if launch_utc >= eff_end:
            return signed_minutes(launch_utc, eff_end)
        # Point launch before the window.
        return signed_minutes(eff_start, launch_utc)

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

        cache_key = (
            policy_hash,
            int(cache_epoch),
            self._advisory_epoch,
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
                return WindowRerankDecision(**{**cached.__dict__, "cache_hit": True})
            self._misses += 1

        def _decision(**kwargs: Any) -> WindowRerankDecision:
            decision = WindowRerankDecision(
                reach_id=reach_id,
                river_name=river_name,
                canonical_grade=canonical_grade,
                grade_level=grade_level,
                base_safety_score=base_safety_score,
                policy_hash=policy_hash,
                cache_epoch=int(cache_epoch),
                **kwargs,
            )
            with self._lock:
                self._cache[cache_key] = decision
            return decision

        try:
            launch_utc = parse_utc_timestamp(launch_time)
        except ValueError:
            return _decision(
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="INVALID_LAUNCH_TIMESTAMP",
                gauge_age_hours=None,
            )

        trip_end = (
            launch_utc + timedelta(minutes=int(trip_duration_minutes))
            if int(trip_duration_minutes) > 0
            else None
        )

        # Gauge freshness is resolved first because observation age feeds the dynamic
        # safety buffer; an unusable gauge cannot justify a navigable decision.
        raw_obs = str(self._field(reach, "gauge_observed_at", "") or "")
        try:
            obs_utc = parse_utc_timestamp(raw_obs)
        except ValueError:
            return _decision(
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="MISSING_OR_INVALID_GAUGE_TS",
                gauge_age_hours=None,
            )

        age_hours = (launch_utc - obs_utc).total_seconds() / 3600.0
        if age_hours < -0.5:
            # Allow tiny clock skew <=30m, reject future-dated observations beyond that
            return _decision(
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="FUTURE_GAUGE_TIMESTAMP",
                gauge_age_hours=round(age_hours, 4),
            )

        effective_age = max(0.0, age_hours)
        max_age_hours = float(policy_payload.get("max_gauge_age_hours", 18.0))
        if effective_age > max_age_hours:
            return _decision(
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="GAUGE_OBSERVATION_STALE",
                gauge_age_hours=round(effective_age, 4),
            )

        raw_windows, advisory_dam_id, advisory_seq = self._resolve_windows(reach)
        travel_lag = int(self._field(reach, "travel_lag_minutes", 0)) if apply_travel_lag else 0

        conflicting: list[str] = []
        specs: list[SpillwayWindowSpec] = []
        for raw_win in raw_windows:
            try:
                peak = float(raw_win.get("peak_discharge_cms", 0.0))
                if apply_travel_lag:
                    leading, trailing = self._dynamic_buffer_minutes(
                        peak_discharge_cms=peak,
                        gauge_age_hours=effective_age,
                        measured_discharge_cms=float(
                            self._field(reach, "discharge_cms", 0.0) or 0.0
                        ),
                        optimal_discharge_cms=float(
                            self._field(reach, "optimal_discharge_cms", 0.0) or 0.0
                        ),
                        policy_payload=policy_payload,
                    )
                else:
                    leading, trailing = 0, 0
                spec = self._build_window_spec(
                    raw_win, travel_lag, leading, trailing, advisory_seq
                )
            except (KeyError, ValueError, TypeError):
                conflicting.append(str(raw_win.get("window_id", "INVALID-WIN")))
                return _decision(
                    decay_factor=0.0,
                    reranked_score=-1.0,
                    allowed=False,
                    exclusion_reason="INVALID_SPILLWAY_WINDOW",
                    gauge_age_hours=round(effective_age, 4),
                    conflicting_window_ids=tuple(conflicting),
                    advisory_dam_id=advisory_dam_id,
                    advisory_sequence=advisory_seq,
                )
            specs.append(spec)
            margin = self._window_margin_minutes(spec, launch_utc, trip_end)
            if margin < 0.0:
                conflicting.append(spec.window_id)

        # Tightest window = smallest signed margin (deepest overlap, else nearest edge).
        tightest: SpillwayWindowSpec | None = None
        tightest_margin: float | None = None
        if specs:
            margins = {
                spec.window_id: self._window_margin_minutes(spec, launch_utc, trip_end)
                for spec in specs
            }
            tightest = min(specs, key=lambda s: margins[s.window_id])
            tightest_margin = margins[tightest.window_id]

        if conflicting:
            return _decision(
                decay_factor=0.0,
                reranked_score=-1.0,
                allowed=False,
                exclusion_reason="SPILLWAY_DANGER_WINDOW",
                gauge_age_hours=round(effective_age, 4),
                conflicting_window_ids=tuple(conflicting),
                safety_margin_minutes=tightest_margin,
                tightest_window_id=tightest.window_id if tightest else None,
                applied_leading_buffer_minutes=tightest.leading_buffer_minutes if tightest else None,
                applied_trailing_buffer_minutes=tightest.trailing_buffer_minutes if tightest else None,
                advisory_dam_id=advisory_dam_id,
                advisory_sequence=advisory_seq,
            )

        half_life_hours = max(0.5, float(policy_payload.get("gauge_half_life_hours", 6.0)))
        decay_factor = math.pow(0.5, effective_age / half_life_hours)
        # Blend base safety score with fresh-gauge multiplier (preserving positive rank order)
        reranked = base_safety_score * (0.65 + 0.35 * decay_factor)

        return _decision(
            decay_factor=decay_factor,
            reranked_score=reranked,
            allowed=True,
            exclusion_reason="NAVIGABLE_CLEAR",
            gauge_age_hours=round(effective_age, 4),
            safety_margin_minutes=tightest_margin,
            tightest_window_id=tightest.window_id if tightest else None,
            applied_leading_buffer_minutes=tightest.leading_buffer_minutes if tightest else None,
            applied_trailing_buffer_minutes=tightest.trailing_buffer_minutes if tightest else None,
            advisory_dam_id=advisory_dam_id,
            advisory_sequence=advisory_seq,
        )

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
        """Filter spillway danger windows and sort remaining navigable reaches by decayed score.

        With identical base safety scores the exponential decay guarantees the
        fresher observation wins; gauge age (ascending) and reach id are explicit
        tie-breakers so an older observation can never rank above a fresher one.
        """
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

        navigable.sort(
            key=lambda d: (
                -d.reranked_score,
                d.gauge_age_hours if d.gauge_age_hours is not None else float("inf"),
                d.reach_id,
            )
        )
        try:
            launch_iso = parse_utc_timestamp(launch_time).isoformat()
        except ValueError:
            launch_iso = launch_time

        with self._lock:
            epoch = self._advisory_epoch

        return SpillwayRerankOutcome(
            launch_utc=launch_iso,
            policy_hash=policy_hash,
            cache_epoch=int(cache_epoch),
            decisions=tuple(decisions),
            navigable_decisions=tuple(navigable),
            excluded_ids=tuple(excluded),
            advisory_epoch=epoch,
        )
