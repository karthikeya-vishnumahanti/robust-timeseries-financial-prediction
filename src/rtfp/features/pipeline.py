"""Modular feature engineering pipeline transforming 26 raw features into 116 leak-free features."""

from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd

from rtfp.config.settings import FeatureConfig
from rtfp.features.interaction_features import add_interaction_and_temporal_features
from rtfp.features.lag_features import add_lag_features
from rtfp.features.rolling_features import (
    add_rolling_mean_std_features,
    add_rolling_skew_features,
    add_rolling_zscore_features,
)
from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


class FeaturePipeline:
    """Composes the 5 leak-free feature groups (total 116 model features):

    - 26 raw features (`f0`..`f25`)
    - 32 lag features (`f0`..`f7` at offsets 1, 2, 3, 5)
    - 48 rolling mean & std features (`f0`..`f5` over windows 3, 7, 14, 28)
    - 4 rolling Z-scores (`f0`..`f3` over window 7, clipped to [-10, +10])
    - 3 rolling skewness (`f0`..`f2` over window 14)
    - 3 interaction/proxy/temporal features (`f0_vol_proxy`, `f0_x_f1`, `temporal_rank`)
    """

    def __init__(
        self,
        config: Optional[FeatureConfig] = None,
        n_raw_features: int = 26,
        symbol_col: str = "symbol_id",
        fill_na_value: Optional[float] = 0.0,
    ) -> None:
        self.config = config or FeatureConfig()
        self.n_raw_features = n_raw_features
        self.symbol_col = symbol_col
        self.fill_na_value = fill_na_value
        self.feature_names_: List[str] = []

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Generate all engineered features identically for train and test sets."""
        raw_cols = [f"f{i}" for i in range(self.n_raw_features)]
        missing_raw = [c for c in raw_cols if c not in df.columns]
        if missing_raw:
            raise KeyError(f"Missing expected raw feature columns: {missing_raw}")

        out = df.copy()
        engineered_cols: List[str] = []

        # 1. Lag features (32)
        lag_base = [f"f{i}" for i in range(self.config.lag_features_count)]
        out, lag_names = add_lag_features(
            out,
            feature_cols=lag_base,
            offsets=self.config.lag_offsets,
            symbol_col=self.symbol_col,
        )
        engineered_cols.extend(lag_names)

        # 2. Rolling mean & std (48)
        roll_base = [f"f{i}" for i in range(self.config.rolling_features_count)]
        out, roll_names = add_rolling_mean_std_features(
            out,
            feature_cols=roll_base,
            windows=self.config.rolling_windows,
            symbol_col=self.symbol_col,
        )
        engineered_cols.extend(roll_names)

        # 3. Rolling Z-scores (4)
        z_base = [f"f{i}" for i in range(self.config.zscore_features_count)]
        out, z_names = add_rolling_zscore_features(
            out,
            feature_cols=z_base,
            window=self.config.zscore_window,
            clip_val=self.config.zscore_clip,
            symbol_col=self.symbol_col,
        )
        engineered_cols.extend(z_names)

        # 4. Rolling skewness (3)
        sk_base = [f"f{i}" for i in range(self.config.skew_features_count)]
        out, sk_names = add_rolling_skew_features(
            out,
            feature_cols=sk_base,
            window=self.config.skew_window,
            symbol_col=self.symbol_col,
        )
        engineered_cols.extend(sk_names)

        # 5. Volatility proxy, interaction, temporal rank (3)
        out, inter_names = add_interaction_and_temporal_features(
            out,
            vol_proxy_window=self.config.vol_proxy_window,
            include_interaction=self.config.include_interaction,
            include_temporal_rank=self.config.include_temporal_rank,
            symbol_col=self.symbol_col,
        )
        engineered_cols.extend(inter_names)

        if self.fill_na_value is not None:
            out[engineered_cols] = out[engineered_cols].fillna(self.fill_na_value)

        self.feature_names_ = raw_cols + engineered_cols
        logger.info(
            "FeaturePipeline produced %d features (%d raw + %d engineered).",
            len(self.feature_names_),
            len(raw_cols),
            len(engineered_cols),
        )
        return out, self.feature_names_
