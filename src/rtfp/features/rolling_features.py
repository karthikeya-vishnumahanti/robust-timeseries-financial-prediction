"""Leak-free rolling statistics: mean/std (48), Z-score (4), and skewness (3)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def _past_rolling(
    df: pd.DataFrame,
    cols: List[str],
    window: int,
    symbol_col: str,
    stat: str,
    min_periods: int = 1,
) -> pd.DataFrame:
    """Compute a strictly past-only rolling statistic within each symbol group.

    Applies `shift(1)` prior to `.rolling(window)` so observation at time `t`
    only depends on `{t-1, t-2, ..., t-window}`.
    """
    shifted = df.groupby(symbol_col, sort=False)[cols].shift(1)
    rolled = shifted.groupby(df[symbol_col], sort=False).rolling(
        window=window, min_periods=min_periods
    )
    if stat == "mean":
        res = rolled.mean()
    elif stat == "std":
        res = rolled.std(ddof=0)
    elif stat == "skew":
        res = rolled.skew()
    else:
        raise ValueError(f"Unsupported rolling stat: {stat}")

    return res.reset_index(level=0, drop=True).reindex(df.index)


def add_rolling_mean_std_features(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    windows: Iterable[int] = (3, 7, 14, 28),
    symbol_col: str = "symbol_id",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add rolling mean (`_rm{w}`) and rolling std (`_rs{w}`) features (48 total)."""
    cols = list(feature_cols)
    window_list = list(windows)
    new_cols: Dict[str, np.ndarray] = {}
    created_names: List[str] = []

    for w in window_list:
        rm = _past_rolling(df, cols, window=w, symbol_col=symbol_col, stat="mean", min_periods=1)
        rs = _past_rolling(df, cols, window=w, symbol_col=symbol_col, stat="std", min_periods=1)
        for col in cols:
            rm_name = f"{col}_rm{w}"
            rs_name = f"{col}_rs{w}"
            new_cols[rm_name] = rm[col].to_numpy(dtype=np.float32)
            new_cols[rs_name] = rs[col].to_numpy(dtype=np.float32)
            created_names.extend([rm_name, rs_name])

    out_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, out_df], axis=1), created_names


def add_rolling_zscore_features(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    window: int = 7,
    clip_val: float = 10.0,
    symbol_col: str = "symbol_id",
    eps: float = 1e-6,
) -> Tuple[pd.DataFrame, List[str]]:
    """Add clipped 7-period rolling Z-score features (`_z{w}`): Z = (x - mu_7) / sigma_7."""
    cols = list(feature_cols)
    rm = _past_rolling(df, cols, window=window, symbol_col=symbol_col, stat="mean", min_periods=1)
    rs = _past_rolling(df, cols, window=window, symbol_col=symbol_col, stat="std", min_periods=1)

    new_cols: Dict[str, np.ndarray] = {}
    created_names: List[str] = []

    for col in cols:
        name = f"{col}_z{window}"
        denom = np.where(rs[col].to_numpy() > eps, rs[col].to_numpy(), np.nan)
        z = (df[col].to_numpy() - rm[col].to_numpy()) / denom
        z = np.clip(z, -clip_val, clip_val)
        new_cols[name] = z.astype(np.float32)
        created_names.append(name)

    out_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, out_df], axis=1), created_names


def add_rolling_skew_features(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    window: int = 14,
    symbol_col: str = "symbol_id",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add 14-period past-only rolling skewness features (`_sk{w}`)."""
    cols = list(feature_cols)
    sk = _past_rolling(df, cols, window=window, symbol_col=symbol_col, stat="skew", min_periods=3)

    new_cols: Dict[str, np.ndarray] = {}
    created_names: List[str] = []
    for col in cols:
        name = f"{col}_sk{window}"
        new_cols[name] = sk[col].to_numpy(dtype=np.float32)
        created_names.append(name)

    out_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, out_df], axis=1), created_names
