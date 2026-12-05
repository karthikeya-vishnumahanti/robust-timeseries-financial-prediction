"""Symbol-level, temporal-clustering, and volatility-regime error analysis."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from rtfp.evaluation.metrics import compute_sharpe_ratio


def analyze_error_by_symbol(
    df: pd.DataFrame,
    y_true_col: str = "y",
    y_pred_col: str = "y_pred",
    symbol_col: str = "symbol_id",
) -> pd.DataFrame:
    """Compute per-symbol MAE, RMSE, and target standard deviation.

    Reproduces Report Section 6.1: symbols with higher target variance exhibit
    systematically higher MAE due to L2/Huber averaging across low-variance symbols.
    """
    work = df[[symbol_col, y_true_col, y_pred_col]].copy()
    work["abs_err"] = np.abs(work[y_true_col] - work[y_pred_col])
    work["sq_err"] = (work[y_true_col] - work[y_pred_col]) ** 2

    summary = (
        work.groupby(symbol_col)
        .agg(
            n_obs=(y_true_col, "count"),
            mae=("abs_err", "mean"),
            mse=("sq_err", "mean"),
            target_std=(y_true_col, "std"),
        )
        .reset_index()
    )
    summary["rmse"] = np.sqrt(summary["mse"])
    return summary.sort_values("mae", ascending=False).reset_index(drop=True)


def analyze_error_over_time(
    df: pd.DataFrame,
    y_true_col: str = "y",
    y_pred_col: str = "y_pred",
    date_col: str = "date_id",
) -> pd.DataFrame:
    """Compute daily MAE and cross-symbol return volatility to expose volatility clustering."""
    work = df[[date_col, y_true_col, y_pred_col]].copy()
    work["abs_err"] = np.abs(work[y_true_col] - work[y_pred_col])

    daily = (
        work.groupby(date_col)
        .agg(
            daily_mae=("abs_err", "mean"),
            cross_symbol_vol=(y_true_col, "std"),
            n_symbols=(y_true_col, "count"),
        )
        .reset_index()
        .sort_values(date_col)
    )
    return daily


def analyze_volatility_regimes(
    daily_pnl_df: pd.DataFrame,
    daily_error_df: pd.DataFrame,
    date_col: str = "date_id",
    periods_per_year: int = 252,
) -> Dict[str, Dict[str, float]]:
    """Split trading days at median cross-symbol volatility into High/Low regimes.

    Reproduces Report Section 6.3: compares Gross & Net Sharpe and MAE across regimes.
    """
    merged = pd.merge(daily_pnl_df, daily_error_df, on=date_col, how="inner")
    if merged.empty:
        return {}

    median_vol = float(merged["cross_symbol_vol"].median())
    merged["regime"] = np.where(
        merged["cross_symbol_vol"] >= median_vol, "high_volatility", "low_volatility"
    )

    results: Dict[str, Dict[str, float]] = {}
    for regime_name, sub in merged.groupby("regime"):
        results[str(regime_name)] = {
            "n_days": float(len(sub)),
            "mean_vol": float(sub["cross_symbol_vol"].mean()),
            "mean_mae": float(sub["daily_mae"].mean()),
            "gross_sharpe": compute_sharpe_ratio(sub["gross_return"].to_numpy(), periods_per_year),
            "net_sharpe": compute_sharpe_ratio(sub["net_return"].to_numpy(), periods_per_year),
            "mean_net_return": float(sub["net_return"].mean()),
        }
    return results
