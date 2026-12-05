"""Classical ARIMA(2,0,2) univariate pedagogical reference."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from rtfp.evaluation.metrics import compute_rmse
from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ARIMAReferenceResult:
    """Outputs and convergence diagnostics from the univariate ARIMA(2,0,2) benchmark."""

    symbol_id: int
    n_train: int
    n_test: int
    rmse: float
    zero_baseline_rmse: float
    convergence_warnings: int
    aic: float


def run_arima_reference(
    df: pd.DataFrame,
    symbol_col: str = "symbol_id",
    target_col: str = "y",
    order: Tuple[int, int, int] = (2, 0, 2),
    n_obs: int = 300,
    train_ratio: float = 0.8,
) -> ARIMAReferenceResult:
    """Fit ARIMA(2,0,2) on the most frequent symbol's target series (Section 6.2/6.5).

    Demonstrates why classical univariate models fail on near-white-noise,
    high-dimensional cross-sectional financial datasets.
    """
    top_symbol = int(df[symbol_col].value_counts().idxmax())
    series = df.loc[df[symbol_col] == top_symbol, target_col].iloc[:n_obs].to_numpy(dtype=np.float64)

    split_idx = max(10, int(len(series) * train_ratio))
    train_y, test_y = series[:split_idx], series[split_idx:]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = ARIMA(train_y, order=order).fit()
        n_warnings = len(caught)

    preds = np.asarray(fitted.forecast(steps=len(test_y)), dtype=np.float64)
    rmse = compute_rmse(test_y, preds)
    zero_rmse = compute_rmse(test_y, np.zeros_like(test_y))

    logger.info(
        "ARIMA%s (symbol=%d, n=%d) | RMSE=%.6f | Zero-forecast RMSE=%.6f | Warnings=%d",
        order,
        top_symbol,
        len(series),
        rmse,
        zero_rmse,
        n_warnings,
    )
    return ARIMAReferenceResult(
        symbol_id=top_symbol,
        n_train=len(train_y),
        n_test=len(test_y),
        rmse=rmse,
        zero_baseline_rmse=zero_rmse,
        convergence_warnings=n_warnings,
        aic=float(fitted.aic),
    )
