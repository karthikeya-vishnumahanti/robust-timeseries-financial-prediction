"""Evaluation metrics, volatility regime diagnostics, and SHAP explainability."""

from rtfp.evaluation.explainability import compute_lgbm_gain_importance, compute_shap_importance
from rtfp.evaluation.metrics import (
    compute_mae,
    compute_pearson_corr,
    compute_r2,
    compute_rmse,
    compute_sharpe_ratio,
    summarize_fold_metrics,
)
from rtfp.evaluation.regime_analysis import (
    analyze_error_by_symbol,
    analyze_error_over_time,
    analyze_volatility_regimes,
)

__all__ = [
    "analyze_error_by_symbol",
    "analyze_error_over_time",
    "analyze_volatility_regimes",
    "compute_lgbm_gain_importance",
    "compute_mae",
    "compute_pearson_corr",
    "compute_r2",
    "compute_rmse",
    "compute_shap_importance",
    "compute_sharpe_ratio",
    "summarize_fold_metrics",
]
