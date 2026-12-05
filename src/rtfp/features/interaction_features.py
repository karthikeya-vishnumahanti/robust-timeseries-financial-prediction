"""Volatility proxy, cross-feature interaction, temporal rank, and cross-sectional rank."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def add_interaction_and_temporal_features(
    df: pd.DataFrame,
    vol_proxy_window: int = 7,
    include_interaction: bool = True,
    include_temporal_rank: bool = True,
    symbol_col: str = "symbol_id",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add volatility proxy, f0*f1 interaction, and normalized per-symbol temporal rank (3 features)."""
    new_cols: Dict[str, np.ndarray] = {}
    created_names: List[str] = []

    # 1. Per-symbol volatility proxy: shifted 7-period rolling std of f0 (test-safe, no target use)
    shifted_f0 = df.groupby(symbol_col, sort=False)["f0"].shift(1)
    vol_proxy = (
        shifted_f0.groupby(df[symbol_col], sort=False)
        .rolling(window=vol_proxy_window, min_periods=1)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
        .reindex(df.index)
    )
    new_cols["f0_vol_proxy"] = vol_proxy.to_numpy(dtype=np.float32)
    created_names.append("f0_vol_proxy")

    # 2. Multiplicative interaction f0 * f1
    if include_interaction:
        new_cols["f0_x_f1"] = (df["f0"].to_numpy() * df["f1"].to_numpy()).astype(np.float32)
        created_names.append("f0_x_f1")

    # 3. Normalized temporal rank within each symbol's timeline [0, 1]
    if include_temporal_rank:
        grp = df.groupby(symbol_col, sort=False)
        pos = grp.cumcount().to_numpy(dtype=np.float32)
        counts = grp[symbol_col].transform("count").to_numpy(dtype=np.float32)
        denom = np.maximum(counts - 1.0, 1.0)
        new_cols["temporal_rank"] = (pos / denom).astype(np.float32)
        created_names.append("temporal_rank")

    out_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, out_df], axis=1), created_names


def add_cross_sectional_rank(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    date_col: str = "date_id",
    time_col: str = "time_id",
) -> Tuple[pd.DataFrame, List[str]]:
    """Optional cross-sectional percentile rank across symbols at each (date_id, time_id)."""
    cols = list(feature_cols)
    ranked = df.groupby([date_col, time_col], sort=False)[cols].rank(pct=True)

    new_cols: Dict[str, np.ndarray] = {}
    created_names: List[str] = []
    for col in cols:
        name = f"{col}_cs_rank"
        new_cols[name] = ranked[col].to_numpy(dtype=np.float32)
        created_names.append(name)

    out_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, out_df], axis=1), created_names
