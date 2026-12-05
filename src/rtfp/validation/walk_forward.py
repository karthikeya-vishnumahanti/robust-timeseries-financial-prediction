"""Expanding Walk-Forward Cross-Validation with purge and embargo zones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class WalkForwardFold:
    """Metadata describing a single purged & embargoed walk-forward fold."""

    fold_id: int
    train_start_date: int
    train_end_date: int
    val_start_date: int
    val_end_date: int
    n_train_rows: int
    n_val_rows: int
    n_purged_dates: int
    n_embargoed_dates: int


class WalkForwardCV:
    """Expanding-window temporal cross-validator with purge gap and embargo buffer.

    Prevents look-ahead bias and serial volatility-regime leakage by:
    1. Strictly ordering folds chronologically by `date_id`.
    2. Removing a `purge_days` buffer immediately between train end and validation start.
    3. Applying an `embargo_pct` buffer after previous validation windows in later folds.
    """

    def __init__(
        self,
        n_splits: int = 4,
        purge_days: int = 2,
        embargo_pct: float = 0.01,
        val_days: Optional[int] = None,
        date_col: str = "date_id",
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if purge_days < 0:
            raise ValueError("purge_days must be non-negative.")
        if not 0.0 <= embargo_pct < 0.5:
            raise ValueError("embargo_pct must be in [0.0, 0.5).")

        self.n_splits = n_splits
        self.purge_days = purge_days
        self.embargo_pct = embargo_pct
        self.val_days = val_days
        self.date_col = date_col
        self.folds_: List[WalkForwardFold] = []

    def split(self, df: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray, WalkForwardFold]]:
        """Yield `(train_idx, val_idx, WalkForwardFold)` tuples of integer positional indices."""
        if self.date_col not in df.columns:
            raise KeyError(f"Date column '{self.date_col}' not found in DataFrame.")

        dates_arr = df[self.date_col].to_numpy()
        unique_dates = np.sort(np.unique(dates_arr))
        n_dates = len(unique_dates)

        val_window = self.val_days
        if val_window is None:
            val_window = max(3, (n_dates - self.purge_days) // (self.n_splits + 2))

        total_val_dates = self.n_splits * val_window
        first_val_pos = n_dates - total_val_dates
        if first_val_pos - self.purge_days < 5:
            raise ValueError(
                f"Insufficient unique dates ({n_dates}) for {self.n_splits} splits "
                f"with val_days={val_window} and purge_days={self.purge_days}."
            )

        embargo_days = int(round(n_dates * self.embargo_pct)) if self.embargo_pct > 0 else 0
        self.folds_.clear()
        embargoed_date_set: set[int] = set()

        for fold_idx in range(self.n_splits):
            val_start_pos = first_val_pos + fold_idx * val_window
            val_end_pos = val_start_pos + val_window  # exclusive
            train_end_pos = val_start_pos - self.purge_days

            raw_train_dates = unique_dates[:train_end_pos]
            val_dates = unique_dates[val_start_pos:val_end_pos]
            purged_dates = unique_dates[train_end_pos:val_start_pos]

            if fold_idx > 0 and embargo_days > 0:
                # Embargo the dates immediately following the previous fold's validation window
                prev_val_end_pos = val_start_pos
                emb_slice = unique_dates[prev_val_end_pos : min(prev_val_end_pos + embargo_days, n_dates)]
                embargoed_date_set.update(int(d) for d in emb_slice)

            train_dates = np.array(
                [d for d in raw_train_dates if int(d) not in embargoed_date_set],
                dtype=unique_dates.dtype,
            )

            train_mask = np.isin(dates_arr, train_dates)
            val_mask = np.isin(dates_arr, val_dates)
            train_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)

            fold_meta = WalkForwardFold(
                fold_id=fold_idx + 1,
                train_start_date=int(train_dates[0]),
                train_end_date=int(train_dates[-1]),
                val_start_date=int(val_dates[0]),
                val_end_date=int(val_dates[-1]),
                n_train_rows=int(len(train_idx)),
                n_val_rows=int(len(val_idx)),
                n_purged_dates=int(len(purged_dates)),
                n_embargoed_dates=int(
                    sum(1 for d in raw_train_dates if int(d) in embargoed_date_set)
                ),
            )
            self.folds_.append(fold_meta)
            logger.info(
                "Fold %d | Train dates [%d..%d] (%d rows) | Purge=%d | Embargo=%d | Val dates [%d..%d] (%d rows)",
                fold_meta.fold_id,
                fold_meta.train_start_date,
                fold_meta.train_end_date,
                fold_meta.n_train_rows,
                fold_meta.n_purged_dates,
                fold_meta.n_embargoed_dates,
                fold_meta.val_start_date,
                fold_meta.val_end_date,
                fold_meta.n_val_rows,
            )
            yield train_idx, val_idx, fold_meta
