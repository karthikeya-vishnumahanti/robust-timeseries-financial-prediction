"""Temporal sorting and structural integrity checks."""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd

from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


def sort_chronologically(
    df: pd.DataFrame,
    symbol_col: str = "symbol_id",
    date_col: str = "date_id",
    time_col: str = "time_id",
) -> pd.DataFrame:
    """Sort panel observations strictly by (symbol_id, date_id, time_id)."""
    sort_keys = [symbol_col, date_col, time_col]
    missing_keys = [k for k in sort_keys if k not in df.columns]
    if missing_keys:
        raise KeyError(f"Missing required sorting columns: {missing_keys}")

    sorted_df = df.sort_values(by=sort_keys, kind="mergesort").reset_index(drop=True)
    logger.info("Sorted %d rows chronologically by %s.", len(sorted_df), sort_keys)
    return sorted_df


def validate_temporal_integrity(
    df: pd.DataFrame,
    required_cols: Iterable[str] | None = None,
    symbol_col: str = "symbol_id",
    date_col: str = "date_id",
    time_col: str = "time_id",
) -> List[str]:
    """Verify required schema, strict temporal ordering per symbol, and unique timestamps.

    Raises:
        ValueError: If any temporal ordering or uniqueness invariant is violated.
    """
    issues: List[str] = []

    if required_cols is not None:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Check duplicates on (symbol_id, date_id, time_id)
    dup_count = int(df.duplicated(subset=[symbol_col, date_col, time_col]).sum())
    if dup_count > 0:
        issues.append(f"Found {dup_count} duplicate ({symbol_col}, {date_col}, {time_col}) rows.")

    # Check monotonic chronological order within each symbol group
    # Construct composite integer timestamp key per row for O(N) vectorized check
    max_time = int(df[time_col].max()) + 1
    composite_time = df[date_col].astype("int64") * max_time + df[time_col].astype("int64")
    prev_symbol = df[symbol_col].shift(1)
    prev_time = composite_time.shift(1)
    same_symbol = df[symbol_col] == prev_symbol
    out_of_order = int((same_symbol & (composite_time < prev_time)).sum())
    if out_of_order > 0:
        issues.append(f"Found {out_of_order} out-of-order temporal transitions within symbols.")

    if issues:
        raise ValueError("Temporal integrity validation failed:\n- " + "\n- ".join(issues))

    logger.info("Temporal integrity validated across %d rows and %d symbols.", len(df), df[symbol_col].nunique())
    return issues
