"""Leak-free, symbol-aware, vectorized feature engineering modules (26 -> 116 features)."""

from rtfp.features.interaction_features import add_interaction_and_temporal_features, add_cross_sectional_rank
from rtfp.features.lag_features import add_lag_features
from rtfp.features.pipeline import FeaturePipeline
from rtfp.features.rolling_features import (
    add_rolling_mean_std_features,
    add_rolling_skew_features,
    add_rolling_zscore_features,
)

__all__ = [
    "FeaturePipeline",
    "add_cross_sectional_rank",
    "add_interaction_and_temporal_features",
    "add_lag_features",
    "add_rolling_mean_std_features",
    "add_rolling_skew_features",
    "add_rolling_zscore_features",
]
