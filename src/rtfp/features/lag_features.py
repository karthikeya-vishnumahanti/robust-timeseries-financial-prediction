"""Lag feature builders (32 features: f0-f7 at offsets 1, 2, 3, 5)."""

from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    feature_cols: Iterable[str],
    offsets: Iterable[int] = (1, 2, 3, 5),
    symbol_col: str = "symbol_id",
) -> Tuple_DF_Cols:
    """Create strictly past lag features grouped by symbol_id.

    Grouping by `symbol_col` guarantees lags never cross instrument boundaries.
    """
    cols = list(feature_cols)
    offset_list = list(offsets)
    grouped = df.groupby(symbol_col, sort=False)

    new_cols: Dict[str, np.ndarray] = {}
    created_names: List[str] = []

    for offset in offset_list:
        if offset <= 0:
            raise ValueError(f"Lag offset must be positive to avoid look-ahead bias; got {offset}.")
        shifted = grouped[cols].shift(offset)
        for col in cols:
            name = f"{col}_lag{offset}"
            new_cols[name] = shifted[col].to_numpy(dtype=np.float32)
            created_names.append(name)

    lag_df = pd.DataFrame(new_cols, index=df.index)
    return pd.concat([df, lag_df], axis=1), created_names


Tuple_DF_Cols = tuple  # Type alias kept clean for Python 3.9+ compatibility
