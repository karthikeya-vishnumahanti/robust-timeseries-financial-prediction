"""End-to-end orchestrator connecting ingestion, features, WFCV, ensemble, SHAP, and backtest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from rtfp.config.settings import PipelineConfig
from rtfp.data.cleaner import DataCleaner
from rtfp.data.loader import load_dataset
from rtfp.data.validator import sort_chronologically, validate_temporal_integrity
from rtfp.evaluation.explainability import compute_lgbm_gain_importance, compute_shap_importance
from rtfp.evaluation.metrics import compute_pearson_corr, compute_rmse, summarize_fold_metrics
from rtfp.evaluation.regime_analysis import (
    analyze_error_by_symbol,
    analyze_error_over_time,
    analyze_volatility_regimes,
)
from rtfp.features.pipeline import FeaturePipeline
from rtfp.models.ensemble import InverseRMSEEnsemble
from rtfp.models.lgbm_model import LightGBMModel
from rtfp.models.ridge_model import RidgeBaseline
from rtfp.models.xgb_model import XGBoostModel
from rtfp.simulation.backtester import TradingBacktester
from rtfp.simulation.cost_model import TransactionCostModel
from rtfp.utils.logging import get_logger
from rtfp.utils.memory import release_memory
from rtfp.validation.walk_forward import WalkForwardCV
from rtfp.visualization.plots import (
    plot_cumulative_pnl,
    plot_daily_mae_and_volatility,
    plot_feature_importance,
    plot_model_rmse_comparison,
    plot_shap_importance,
)

logger = get_logger(__name__)


class FinancialPredictionPipeline:
    """Reproducible multi-stage pipeline for financial return prediction and evaluation."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run(self, run_shap: bool = True, save_plots: bool = True) -> Dict[str, Any]:
        """Execute full pipeline from raw CSV/Parquet to evaluation summary and artifacts."""
        cfg = self.config
        raw_cols = [f"f{i}" for i in range(cfg.data.n_raw_features)]

        # 1. Load & downcast
        train_df = load_dataset(
            cfg.data.train_path,
            downcast=cfg.data.downcast_dtypes,
            n_raw_features=cfg.data.n_raw_features,
            is_train=True,
        )
        test_path = Path(cfg.data.test_path)
        has_test = test_path.exists()
        test_df = (
            load_dataset(
                test_path,
                downcast=cfg.data.downcast_dtypes,
                n_raw_features=cfg.data.n_raw_features,
                is_train=False,
            )
            if has_test
            else None
        )

        # 2. Temporal sorting & validation
        train_df = sort_chronologically(
            train_df,
            symbol_col=cfg.data.symbol_col,
            date_col=cfg.data.date_col,
            time_col=cfg.data.time_col,
        )
        validate_temporal_integrity(
            train_df,
            required_cols=[cfg.data.id_col, cfg.data.date_col, cfg.data.time_col, cfg.data.symbol_col, cfg.data.target_col] + raw_cols,
            symbol_col=cfg.data.symbol_col,
            date_col=cfg.data.date_col,
            time_col=cfg.data.time_col,
        )

        # 3. Inf->NaN sanitization & per-symbol median imputation (fit on train only)
        cleaner = DataCleaner(symbol_col=cfg.data.symbol_col)
        train_df = cleaner.fit_transform(train_df, feature_cols=raw_cols)
        if test_df is not None:
            test_df = sort_chronologically(
                test_df,
                symbol_col=cfg.data.symbol_col,
                date_col=cfg.data.date_col,
                time_col=cfg.data.time_col,
            )
            test_df = cleaner.transform(test_df)

        # 4. Leak-free feature engineering (26 -> 116 features)
        feat_pipe = FeaturePipeline(
            config=cfg.features,
            n_raw_features=cfg.data.n_raw_features,
            symbol_col=cfg.data.symbol_col,
        )
        train_df, feature_cols = feat_pipe.transform(train_df)
        if test_df is not None:
            test_df, _ = feat_pipe.transform(test_df)

        X_all = train_df[feature_cols]
        y_all = train_df[cfg.data.target_col].to_numpy(dtype=np.float64)

        # 5. Purged & Embargoed Walk-Forward Validation
        wf_cv = WalkForwardCV(
            n_splits=cfg.validation.n_splits,
            purge_days=cfg.validation.purge_days,
            embargo_pct=cfg.validation.embargo_pct,
            val_days=cfg.validation.val_days,
            date_col=cfg.data.date_col,
        )

        model_names = ["Ridge", "LightGBM", "XGBoost"]
        fold_rmses: Dict[str, List[float]] = {m: [] for m in model_names}
        oof_preds: Dict[str, np.ndarray] = {
            m: np.full(len(train_df), np.nan, dtype=np.float64) for m in model_names
        }
        test_preds_acc: Dict[str, np.ndarray] = (
            {m: np.zeros(len(test_df), dtype=np.float64) for m in model_names}
            if test_df is not None
            else {}
        )
        n_folds_completed = 0
        last_lgb_model: Optional[LightGBMModel] = None

        for tr_idx, va_idx, fold_meta in wf_cv.split(train_df):
            n_folds_completed += 1
            X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
            X_va, y_va = X_all.iloc[va_idx], y_all[va_idx]

            models = {
                "Ridge": RidgeBaseline(alpha=float(cfg.models.ridge.get("alpha", 10.0))),
                "LightGBM": LightGBMModel(params=dict(cfg.models.lightgbm)),
                "XGBoost": XGBoostModel(params=dict(cfg.models.xgboost)),
            }

            for m_name, model in models.items():
                model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
                va_pred = model.predict(X_va)
                oof_preds[m_name][va_idx] = va_pred
                rmse = compute_rmse(y_va, va_pred)
                fold_rmses[m_name].append(rmse)
                logger.info("Fold %d | %-8s RMSE = %.6f", fold_meta.fold_id, m_name, rmse)

                if test_df is not None:
                    test_preds_acc[m_name] += model.predict(test_df[feature_cols])

            last_lgb_model = models["LightGBM"]  # type: ignore[assignment]
            release_memory(X_tr, X_va)

        # 6. Model summaries & Inverse-RMSE Ensemble
        model_summaries: Dict[str, Dict[str, float]] = {
            m: summarize_fold_metrics(fold_rmses[m]) for m in model_names
        }
        mean_rmses = {m: model_summaries[m]["mean_wf_rmse"] for m in model_names}

        valid_oof_mask = ~np.isnan(oof_preds["LightGBM"])
        ensemble = InverseRMSEEnsemble()
        weights = ensemble.fit_weights(mean_rmses)

        aligned_oof = {m: oof_preds[m][valid_oof_mask] for m in model_names}
        ens_oof_valid = ensemble.combine(aligned_oof)
        y_oof_valid = y_all[valid_oof_mask]

        ens_oof_rmse = compute_rmse(y_oof_valid, ens_oof_valid)
        ens_oof_corr = compute_pearson_corr(y_oof_valid, ens_oof_valid)
        lgb_oof_corr = compute_pearson_corr(y_oof_valid, aligned_oof["LightGBM"])

        logger.info(
            "OOF Summary | Ensemble RMSE=%.6f | Ensemble Corr=%.6f | LightGBM Corr=%.6f",
            ens_oof_rmse,
            ens_oof_corr,
            lgb_oof_corr,
        )

        # 7. Explainability (Gain + SHAP)
        gain_df = None
        shap_df = None
        if last_lgb_model is not None:
            gain_df = compute_lgbm_gain_importance(
                last_lgb_model.model,
                feature_names=feature_cols,
                top_k=cfg.explainability.top_k_features,
            )
            if run_shap:
                try:
                    shap_df = compute_shap_importance(
                        last_lgb_model.model,
                        X_df=X_all.iloc[valid_oof_mask],
                        sample_size=cfg.explainability.shap_sample_size,
                        top_k=cfg.explainability.top_k_features,
                        random_state=cfg.seed,
                    )
                except Exception as exc:  # pragma: no cover - optional runtime guard
                    logger.warning("SHAP computation skipped due to error: %s", exc)

        # 8. Trading Simulation & Regime Analysis
        oof_frame = train_df.loc[
            valid_oof_mask, [cfg.data.symbol_col, cfg.data.date_col, cfg.data.time_col, cfg.data.target_col]
        ].copy()
        oof_frame["y_pred"] = ens_oof_valid

        cost_model = TransactionCostModel(
            transaction_cost_bps=cfg.trading.transaction_cost_bps,
            slippage_bps=cfg.trading.slippage_bps,
        )
        backtester = TradingBacktester(
            cost_model=cost_model,
            trading_days_per_year=cfg.trading.trading_days_per_year,
        )
        bt_res = backtester.run(
            oof_frame,
            y_true_col=cfg.data.target_col,
            y_pred_col="y_pred",
            symbol_col=cfg.data.symbol_col,
            date_col=cfg.data.date_col,
            time_col=cfg.data.time_col,
        )

        sym_err = analyze_error_by_symbol(
            oof_frame, y_true_col=cfg.data.target_col, y_pred_col="y_pred", symbol_col=cfg.data.symbol_col
        )
        daily_err = analyze_error_over_time(
            oof_frame, y_true_col=cfg.data.target_col, y_pred_col="y_pred", date_col=cfg.data.date_col
        )
        regimes = analyze_volatility_regimes(
            bt_res.daily_df,
            daily_err,
            date_col=cfg.data.date_col,
            periods_per_year=cfg.trading.trading_days_per_year,
        )

        # 9. Save plots, test submission, and summary report
        reports_dir = Path(cfg.output.reports_dir)
        figures_dir = Path(cfg.output.figures_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)

        if save_plots:
            rmse_plot_map = dict(mean_rmses)
            rmse_plot_map["Ensemble"] = ens_oof_rmse
            plot_model_rmse_comparison(rmse_plot_map, figures_dir / "model_rmse_comparison.png")
            plot_cumulative_pnl(
                bt_res.daily_df,
                net_sharpe=bt_res.net_sharpe,
                net_pnl=bt_res.total_net_pnl,
                output_path=figures_dir / "cumulative_pnl.png",
            )
            plot_daily_mae_and_volatility(daily_err, figures_dir / "daily_mae_volatility.png")
            if gain_df is not None:
                plot_feature_importance(gain_df, figures_dir / "lgbm_gain_importance.png")
            if shap_df is not None:
                plot_shap_importance(
                    shap_df,
                    figures_dir / "shap_importance.png",
                    n_samples=min(cfg.explainability.shap_sample_size, int(valid_oof_mask.sum())),
                )

        if test_df is not None and n_folds_completed > 0:
            avg_test_preds = {m: test_preds_acc[m] / n_folds_completed for m in model_names}
            ens_test_pred = ensemble.combine(avg_test_preds)
            sub = pd.DataFrame({cfg.data.id_col: test_df[cfg.data.id_col], cfg.data.target_col: ens_test_pred})
            sub.to_csv(reports_dir / "submission.csv", index=False)
            logger.info("Saved submission predictions to %s (%d rows).", reports_dir / "submission.csv", len(sub))

        summary: Dict[str, Any] = {
            "n_features": len(feature_cols),
            "n_train_rows": len(train_df),
            "n_oof_rows": int(valid_oof_mask.sum()),
            "model_wf_metrics": model_summaries,
            "ensemble_weights": weights,
            "ensemble_oof_rmse": ens_oof_rmse,
            "ensemble_oof_corr": ens_oof_corr,
            "lgbm_oof_corr": lgb_oof_corr,
            "trading_simulation": {
                "mean_gross_return": bt_res.mean_gross_return,
                "mean_net_return": bt_res.mean_net_return,
                "gross_sharpe": bt_res.gross_sharpe,
                "net_sharpe": bt_res.net_sharpe,
                "total_gross_pnl": bt_res.total_gross_pnl,
                "total_net_pnl": bt_res.total_net_pnl,
                "avg_daily_turnover": bt_res.avg_daily_turnover,
            },
            "volatility_regimes": regimes,
            "top_symbol_error_rows": sym_err.head(5).to_dict(orient="records"),
        }
        with (reports_dir / "pipeline_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        logger.info("Pipeline completed successfully. Summary written to %s", reports_dir / "pipeline_summary.json")
        return summary
