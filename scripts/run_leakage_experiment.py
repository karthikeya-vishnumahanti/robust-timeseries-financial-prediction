"""CLI script reproducing the Section 7 Data Leakage Detection Experiment."""

from __future__ import annotations

import argparse

from rtfp.config.settings import load_config
from rtfp.data.cleaner import DataCleaner
from rtfp.data.loader import load_dataset
from rtfp.data.validator import sort_chronologically
from rtfp.features.pipeline import FeaturePipeline
from rtfp.validation.leakage_checks import run_leakage_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run intentional future-leakage ablation experiment.")
    parser.add_argument("--config", type=str, default="configs/demo.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_cols = [f"f{i}" for i in range(cfg.data.n_raw_features)]

    df = load_dataset(cfg.data.train_path, downcast=cfg.data.downcast_dtypes, n_raw_features=cfg.data.n_raw_features)
    df = sort_chronologically(df, symbol_col=cfg.data.symbol_col, date_col=cfg.data.date_col, time_col=cfg.data.time_col)
    df = DataCleaner(symbol_col=cfg.data.symbol_col).fit_transform(df, feature_cols=raw_cols)
    df, feature_cols = FeaturePipeline(config=cfg.features, n_raw_features=cfg.data.n_raw_features).transform(df)

    res = run_leakage_ablation(
        df,
        feature_cols=feature_cols,
        target_col=cfg.data.target_col,
        symbol_col=cfg.data.symbol_col,
        date_col=cfg.data.date_col,
        n_splits=cfg.validation.n_splits,
        purge_days=cfg.validation.purge_days,
        alpha=float(cfg.models.ridge.get("alpha", 10.0)),
    )
    print("\n=== Data Leakage Ablation Results ===")
    print(f"Clean Walk-Forward : RMSE={res.clean_wf_rmse:.6f} | Corr={res.clean_wf_corr:.4f} | R2={res.clean_wf_r2:.4f}")
    print(f"Random K-Fold      : RMSE={res.random_kfold_rmse:.6f} | Corr={res.random_kfold_corr:.4f}")
    print(f"Future Shift (-1)  : RMSE={res.future_leak_rmse:.6f} | Corr={res.future_leak_corr:.4f} | R2={res.future_leak_r2:.4f}")


if __name__ == "__main__":
    main()
