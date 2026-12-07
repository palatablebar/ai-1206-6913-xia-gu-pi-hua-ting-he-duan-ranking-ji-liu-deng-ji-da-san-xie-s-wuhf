"""Contracts for Welford hydrological feature statistics and standardized reach vectors."""

from __future__ import annotations

from dataclasses import dataclass, field

HYDROLOGY_FEATURE_KEYS: tuple[str, ...] = (
    "drop_m_per_km",
    "flow_velocity_mps",
    "discharge_cms",
    "water_temp_c",
    "eddy_density",
)

DEFAULT_EPS: float = 1e-6


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Immutable statistics for a single hydrological feature."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_dev: float
    status_code: str


@dataclass(frozen=True)
class WelfordSnapshot:
    """Frozen multi-feature reference baseline used for deterministic inference."""

    eps: float
    ddof: int
    features: dict[str, WelfordFeatureStats]

    def to_dict(self) -> dict[str, dict[str, float | int | str]]:
        return {
            name: {
                "count": stats.count,
                "mean": stats.mean,
                "m2": stats.m2,
                "variance": stats.variance,
                "std_dev": stats.std_dev,
                "status_code": stats.status_code,
            }
            for name, stats in self.features.items()
        }


@dataclass(frozen=True)
class NormalizedReachFeatures:
    """Standardized hydrological feature vector for a single canyon reach."""

    reach_id: str
    z_scores: dict[str, float]
    l2_z_norm: float
    max_abs_z: float
    clamped_features: tuple[str, ...] = field(default_factory=tuple)
    status_flags: tuple[str, ...] = field(default_factory=tuple)
