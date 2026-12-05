"""Regression, correlation, and risk-adjusted trading performance metrics."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_t - y_p)))


def compute_pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation coefficient; returns 0.0 when either series is constant."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.size < 2 or np.std(y_t) < 1e-12 or np.std(y_p) < 1e-12:
        return 0.0
    corr = np.corrcoef(y_t, y_p)[0, 1]
    return 0.0 if np.isnan(corr) else float(corr)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def compute_sharpe_ratio(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio (assuming zero risk-free rate)."""
    r = np.asarray(returns, dtype=np.float64)
    if r.size < 2:
        return 0.0
    std = float(np.std(r, ddof=1))
    if std < 1e-12:
        return 0.0
    return float((np.mean(r) / std) * np.sqrt(periods_per_year))


def summarize_fold_metrics(fold_rmses: Iterable[float]) -> Dict[str, float]:
    """Summarize mean, std, best (min), and worst (max) RMSE across walk-forward folds."""
    arr = np.asarray(list(fold_rmses), dtype=np.float64)
    return {
        "mean_wf_rmse": float(np.mean(arr)),
        "std_wf_rmse": float(np.std(arr, ddof=0)),
        "best_fold_rmse": float(np.min(arr)),
        "worst_fold_rmse": float(np.max(arr)),
    }
