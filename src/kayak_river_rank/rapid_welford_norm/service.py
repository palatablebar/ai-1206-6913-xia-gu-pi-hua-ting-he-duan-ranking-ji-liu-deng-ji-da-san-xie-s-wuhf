"""Online single-pass Welford accumulator and zero-variance safe feature standardizer."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from .contracts import (
    DEFAULT_EPS,
    HYDROLOGY_FEATURE_KEYS,
    NormalizedReachFeatures,
    WelfordFeatureStats,
    WelfordSnapshot,
)


class WelfordAccumulator:
    """Numerically stable single-pass online mean and variance accumulator."""

    def __init__(
        self,
        feature_name: str,
        count: int = 0,
        mean: float = 0.0,
        m2: float = 0.0,
        eps: float = DEFAULT_EPS,
    ) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError("eps must be positive and finite")
        self.feature_name = feature_name
        self.count = max(0, int(count))
        self.mean = float(mean) if math.isfinite(mean) else 0.0
        self.m2 = max(0.0, float(m2)) if math.isfinite(m2) else 0.0
        self.eps = float(eps)
        self.skipped_nonfinite = 0

    def update(self, value: float) -> bool:
        """Ingest one observation in a single pass; reject NaN/Inf without corrupting state."""
        try:
            x = float(value)
        except (TypeError, ValueError):
            self.skipped_nonfinite += 1
            return False
        if not math.isfinite(x):
            self.skipped_nonfinite += 1
            return False
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2
        if self.m2 < 0.0:
            self.m2 = 0.0
        return True

    def update_many(self, values: Iterable[float]) -> int:
        accepted = 0
        for item in values:
            if self.update(item):
                accepted += 1
        return accepted

    def merge(self, other: "WelfordAccumulator") -> "WelfordAccumulator":
        """Combine two independent Welford accumulators using Chan's parallel formula."""
        if other.feature_name != self.feature_name:
            raise ValueError(
                f"feature mismatch: {self.feature_name} vs {other.feature_name}"
            )
        if other.count == 0:
            return WelfordAccumulator(
                self.feature_name, self.count, self.mean, self.m2, self.eps
            )
        if self.count == 0:
            return WelfordAccumulator(
                other.feature_name, other.count, other.mean, other.m2, min(self.eps, other.eps)
            )
        total_count = self.count + other.count
        delta = other.mean - self.mean
        merged_mean = self.mean + delta * (other.count / total_count)
        merged_m2 = (
            self.m2
            + other.m2
            + (delta * delta) * (self.count * other.count / total_count)
        )
        return WelfordAccumulator(
            self.feature_name,
            total_count,
            merged_mean,
            max(0.0, merged_m2),
            max(self.eps, other.eps),
        )

    def variance(self, ddof: int = 0) -> tuple[float, str]:
        """Compute bounded variance with zero-sample and constant-series guards."""
        if self.count == 0:
            return 0.0, "EMPTY_SAMPLES"
        if self.count <= ddof:
            return 0.0, "INSUFFICIENT_SAMPLES"
        raw_var = max(0.0, self.m2 / float(self.count - ddof))
        if raw_var <= self.eps * self.eps:
            return raw_var, "ZERO_VARIANCE_CLAMPED"
        return raw_var, "OK"

    def std_dev(self, ddof: int = 0) -> tuple[float, str]:
        """Return strictly positive denominator std_dev >= sqrt(eps)."""
        var, status = self.variance(ddof=ddof)
        if status in {"EMPTY_SAMPLES", "INSUFFICIENT_SAMPLES", "ZERO_VARIANCE_CLAMPED"}:
            safe_std = math.sqrt(var + self.eps)
            return safe_std, status
        return math.sqrt(var + self.eps), "OK"

    def freeze(self, ddof: int = 0) -> WelfordFeatureStats:
        var, status = self.variance(ddof=ddof)
        std, _ = self.std_dev(ddof=ddof)
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=var,
            std_dev=std,
            status_code=status,
        )

    def standardize(self, value: float, ddof: int = 0, clip_z: float | None = 12.0) -> tuple[float, str]:
        """Standardize a single observation without ever dividing by zero."""
        try:
            x = float(value)
        except (TypeError, ValueError):
            return 0.0, "NON_NUMERIC_FALLBACK"
        if not math.isfinite(x):
            return 0.0, "NON_FINITE_FALLBACK"
        if self.count == 0:
            return 0.0, "EMPTY_SAMPLES"
        std, status = self.std_dev(ddof=ddof)
        denom = max(std, math.sqrt(self.eps))
        z = (x - self.mean) / denom
        if clip_z is not None and clip_z > 0.0:
            if z > clip_z:
                z = clip_z
            elif z < -clip_z:
                z = -clip_z
        return z, status


class RapidWelfordNormService:
    """Fits and applies frozen Welford baselines across all canyon hydrology features."""

    def __init__(
        self,
        feature_keys: tuple[str, ...] = HYDROLOGY_FEATURE_KEYS,
        eps: float = DEFAULT_EPS,
        ddof: int = 0,
        clip_z: float | None = 12.0,
    ) -> None:
        self.feature_keys = tuple(feature_keys)
        self.eps = float(eps)
        self.ddof = int(ddof)
        self.clip_z = clip_z

    def fit_snapshot(self, records: Iterable[Mapping[str, Any] | Any]) -> WelfordSnapshot:
        """Fit single-pass Welford accumulators over reach records and freeze baseline."""
        accs = {
            key: WelfordAccumulator(feature_name=key, eps=self.eps)
            for key in self.feature_keys
        }
        for rec in records:
            for key in self.feature_keys:
                val = rec.get(key) if isinstance(rec, Mapping) else getattr(rec, key, None)
                if val is not None:
                    accs[key].update(val)
        frozen = {key: acc.freeze(ddof=self.ddof) for key, acc in accs.items()}
        return WelfordSnapshot(eps=self.eps, ddof=self.ddof, features=frozen)

    def load_snapshot(self, raw_stats: Mapping[str, Mapping[str, Any]]) -> WelfordSnapshot:
        """Construct a frozen snapshot from persisted policy baseline statistics."""
        frozen: dict[str, WelfordFeatureStats] = {}
        for key in self.feature_keys:
            entry = raw_stats.get(key, {})
            acc = WelfordAccumulator(
                feature_name=key,
                count=int(entry.get("count", 0)),
                mean=float(entry.get("mean", 0.0)),
                m2=float(entry.get("m2", 0.0)),
                eps=self.eps,
            )
            frozen[key] = acc.freeze(ddof=self.ddof)
        return WelfordSnapshot(eps=self.eps, ddof=self.ddof, features=frozen)

    def normalize_reach(
        self,
        reach: Mapping[str, Any] | Any,
        snapshot: WelfordSnapshot,
    ) -> NormalizedReachFeatures:
        """Standardize one reach independently against frozen Welford statistics."""
        reach_id = (
            str(reach.get("reach_id", "0000"))
            if isinstance(reach, Mapping)
            else str(getattr(reach, "reach_id", "0000"))
        )
        z_scores: dict[str, float] = {}
        clamped_features: list[str] = []
        status_flags: list[str] = []
        sq_sum = 0.0
        max_abs = 0.0

        for key in self.feature_keys:
            stats = snapshot.features.get(key)
            if stats is None:
                z_scores[key] = 0.0
                status_flags.append(f"{key}:MISSING_BASELINE")
                continue
            acc = WelfordAccumulator(
                feature_name=key,
                count=stats.count,
                mean=stats.mean,
                m2=stats.m2,
                eps=snapshot.eps,
            )
            raw_val = reach.get(key) if isinstance(reach, Mapping) else getattr(reach, key, 0.0)
            z, status = acc.standardize(raw_val, ddof=snapshot.ddof, clip_z=self.clip_z)
            z_scores[key] = z
            sq_sum += z * z
            abs_z = abs(z)
            if abs_z > max_abs:
                max_abs = abs_z
            if status != "OK":
                clamped_features.append(key)
                status_flags.append(f"{key}:{status}")

        return NormalizedReachFeatures(
            reach_id=reach_id,
            z_scores=z_scores,
            l2_z_norm=math.sqrt(sq_sum),
            max_abs_z=max_abs,
            clamped_features=tuple(clamped_features),
            status_flags=tuple(status_flags),
        )

    def normalize_batch(
        self,
        reaches: Iterable[Mapping[str, Any] | Any],
        snapshot: WelfordSnapshot,
    ) -> tuple[NormalizedReachFeatures, ...]:
        """Standardize each reach strictly against the frozen snapshot (batch-invariant)."""
        return tuple(self.normalize_reach(reach, snapshot) for reach in reaches)
