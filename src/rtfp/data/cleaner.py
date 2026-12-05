"""Data cleaning: inf-to-NaN sanitization and per-symbol median imputation."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """Sanitize infinite values and impute missing entries using per-symbol medians.

    Fit on training data to record per-symbol medians and a global median fallback,
    ensuring zero test-to-train or cross-symbol leakage during inference.
    """

    def __init__(self, symbol_col: str = "symbol_id") -> None:
        self.symbol_col = symbol_col
        self.symbol_medians_: Dict[str, pd.Series] = {}
        self.global_medians_: Dict[str, float] = {}
        self.feature_cols_: List[str] = []

    @staticmethod
    def replace_infinities(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
        """Replace +inf and -inf values with NaN in-place-safe copy."""
        out = df.copy()
        col_list = list(cols)
        out[col_list] = out[col_list].replace([np.inf, -np.inf], np.nan)
        return out

    def fit(self, df: pd.DataFrame, feature_cols: List[str]) -> "DataCleaner":
        """Compute per-symbol and global medians from training data only."""
        self.feature_cols_ = list(feature_cols)
        sanitized = self.replace_infinities(df, self.feature_cols_)

        self.symbol_medians_.clear()
        self.global_medians_.clear()

        grouped = sanitized.groupby(self.symbol_col, sort=False)
        for col in self.feature_cols_:
            global_med = float(sanitized[col].median())
            if np.isnan(global_med):
                global_med = 0.0
            self.global_medians_[col] = global_med
            self.symbol_medians_[col] = grouped[col].median().fillna(global_med)

        missing_counts = sanitized[self.feature_cols_].isna().sum()
        cols_with_missing = int((missing_counts > 0).sum())
        logger.info(
            "Fitted DataCleaner on %d features (%d columns contain NaN/Inf).",
            len(self.feature_cols_),
            cols_with_missing,
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned per-symbol median imputation with global fallback."""
        if not self.feature_cols_:
            raise RuntimeError("DataCleaner must be fitted before calling transform().")

        out = self.replace_infinities(df, self.feature_cols_)
        symbols = out[self.symbol_col]

        for col in self.feature_cols_:
            mask = out[col].isna()
            if not mask.any():
                continue
            mapped = symbols[mask].map(self.symbol_medians_[col])
            mapped = mapped.fillna(self.global_medians_[col])
            out.loc[mask, col] = mapped.astype(out[col].dtype)

        return out

    def fit_transform(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Fit on df and return imputed copy."""
        return self.fit(df, feature_cols).transform(df)
