"""CLI script executing the classical ARIMA(2,0,2) univariate benchmark."""

from __future__ import annotations

import argparse

from rtfp.config.settings import load_config
from rtfp.data.loader import load_dataset
from rtfp.data.validator import sort_chronologically
from rtfp.models.arima_reference import run_arima_reference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classical ARIMA(2,0,2) univariate reference.")
    parser.add_argument("--config", type=str, default="configs/demo.yaml")
    parser.add_argument("--n-obs", type=int, default=300)
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = load_dataset(cfg.data.train_path, downcast=cfg.data.downcast_dtypes, n_raw_features=cfg.data.n_raw_features)
    df = sort_chronologically(df, symbol_col=cfg.data.symbol_col, date_col=cfg.data.date_col, time_col=cfg.data.time_col)

    res = run_arima_reference(df, symbol_col=cfg.data.symbol_col, target_col=cfg.data.target_col, n_obs=args.n_obs)
    print("\n=== Classical ARIMA(2,0,2) Reference ===")
    print(f"Symbol ID            : {res.symbol_id}")
    print(f"Train / Test Obs     : {res.n_train} / {res.n_test}")
    print(f"ARIMA RMSE           : {res.rmse:.6f}")
    print(f"Zero-Forecast RMSE   : {res.zero_baseline_rmse:.6f}")
    print(f"Convergence Warnings : {res.convergence_warnings}")
    print(f"AIC                  : {res.aic:.2f}")


if __name__ == "__main__":
    main()
