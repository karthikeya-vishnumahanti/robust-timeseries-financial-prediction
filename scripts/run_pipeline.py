"""CLI entrypoint for running the full Walk-Forward Financial Prediction Pipeline."""

from __future__ import annotations

import argparse
import json

from rtfp.config.settings import load_config
from rtfp.pipeline import FinancialPredictionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Robust Time-Series Financial Prediction pipeline.")
    parser.add_argument("--config", type=str, default="configs/demo.yaml", help="Path to YAML config file.")
    parser.add_argument("--skip-shap", action="store_true", help="Skip TreeSHAP explainability calculation.")
    parser.add_argument("--no-plots", action="store_true", help="Disable writing PNG figures to reports/figures.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = FinancialPredictionPipeline(cfg)
    summary = pipeline.run(run_shap=not args.skip_shap, save_plots=not args.no_plots)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
