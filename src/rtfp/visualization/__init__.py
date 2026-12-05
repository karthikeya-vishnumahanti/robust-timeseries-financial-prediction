"""Publication-grade Matplotlib visualizations for pipeline outputs."""

from rtfp.visualization.plots import (
    plot_cumulative_pnl,
    plot_daily_mae_and_volatility,
    plot_feature_importance,
    plot_model_rmse_comparison,
    plot_shap_importance,
)

__all__ = [
    "plot_cumulative_pnl",
    "plot_daily_mae_and_volatility",
    "plot_feature_importance",
    "plot_model_rmse_comparison",
    "plot_shap_importance",
]
