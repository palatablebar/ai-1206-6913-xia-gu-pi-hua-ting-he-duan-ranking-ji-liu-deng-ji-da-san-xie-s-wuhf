"""Single-pass Welford hydrological feature normalization with zero-variance protection."""

from .contracts import (
    DEFAULT_EPS,
    HYDROLOGY_FEATURE_KEYS,
    NormalizedReachFeatures,
    WelfordFeatureStats,
    WelfordSnapshot,
)
from .service import RapidWelfordNormService, WelfordAccumulator

__all__ = [
    "DEFAULT_EPS",
    "HYDROLOGY_FEATURE_KEYS",
    "NormalizedReachFeatures",
    "WelfordFeatureStats",
    "WelfordSnapshot",
    "WelfordAccumulator",
    "RapidWelfordNormService",
]
