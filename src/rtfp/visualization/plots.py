"""Matplotlib plots matching the project report diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_model_rmse_comparison(
    model_rmses: Dict[str, float],
    output_path: str | Path,
) -> Path:
    """Bar chart comparing Walk-Forward RMSE across Ridge, LightGBM, XGBoost, and Ensemble."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    names = list(model_rmses.keys())
    values = [model_rmses[k] for k in names]
    colors = ["#4A90D9", "#F5C242", "#52B788", "#6C5CE7"][: len(names)]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, values, color=colors, edgecolor="#1F2937", linewidth=0.8)
    min_val = min(values)
    max_val = max(values)
    margin = max((max_val - min_val) * 0.4, 1e-4)
    ax.set_ylim(max(0.0, min_val - margin), max_val + margin)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:.5f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_ylabel("Mean Walk-Forward RMSE")
    ax.set_title("Walk-Forward RMSE by Model (lower is better)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_feature_importance(
    gain_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "LightGBM Feature Importance (Top 20 — Gain)",
) -> Path:
    """Horizontal bar plot of top LightGBM gain features."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ordered = gain_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ordered["feature"], ordered["gain"], color="#4C9F5C")
    ax.set_xlabel("Gain")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_shap_importance(
    shap_df: pd.DataFrame,
    output_path: str | Path,
    n_samples: int = 3000,
) -> Path:
    """Horizontal bar plot of Mean |SHAP| feature importance."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ordered = shap_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ordered["feature"], ordered["mean_abs_shap"], color="#7E68A8")
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title(f"SHAP Mean |Value| — Top {len(ordered)} (n={n_samples:,})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_cumulative_pnl(
    daily_df: pd.DataFrame,
    net_sharpe: float,
    net_pnl: float,
    output_path: str | Path,
) -> Path:
    """Cumulative Gross vs Net (after costs) PnL curve."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(daily_df))
    ax.plot(x, daily_df["cum_gross_pnl"], label="Gross", color="#2E7D32", linewidth=1.8)
    ax.plot(
        x,
        daily_df["cum_net_pnl"],
        label="Net (after costs)",
        color="#B71C1C",
        linestyle="--",
        linewidth=1.8,
    )
    ax.fill_between(x, daily_df["cum_net_pnl"], 0, where=(daily_df["cum_net_pnl"] < 0), color="#B71C1C", alpha=0.08)
    ax.axhline(0.0, color="#6B7280", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Date-index step")
    ax.set_ylabel("Cumulative Return")
    ax.set_title(
        f"Cumulative PnL — Long/Short Strategy\nNet Sharpe={net_sharpe:.3f}   Net PnL={net_pnl:.4f}"
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_daily_mae_and_volatility(
    daily_error_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Dual-axis plot of Daily MAE and cross-symbol return volatility over time."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(daily_error_df["date_id"], daily_error_df["daily_mae"], color="#1D4ED8", label="Daily MAE")
    ax1.set_xlabel("date_id")
    ax1.set_ylabel("Daily MAE", color="#1D4ED8")

    ax2 = ax1.twinx()
    ax2.plot(
        daily_error_df["date_id"],
        daily_error_df["cross_symbol_vol"],
        color="#D97706",
        alpha=0.6,
        linestyle="--",
        label="Cross-Symbol Vol",
    )
    ax2.set_ylabel("Cross-Symbol Return Std", color="#D97706")
    ax1.set_title("Temporal Error Clustering: Daily MAE vs Market Volatility")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
