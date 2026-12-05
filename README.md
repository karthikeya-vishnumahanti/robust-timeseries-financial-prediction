# Robust Time-Series Financial Prediction with Leakage Analysis and Walk-Forward Validation

[![CI](https://github.com/karthikeya-vishnumahanti/robust-timeseries-financial-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/karthikeya-vishnumahanti/robust-timeseries-financial-prediction/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **EC 399 Mini Project II** — Department of Electronics and Communication Engineering, **National Institute of Technology Andhra Pradesh (NIT-AP)**  
> **Team (Batch 32):** Jahnavi V (`623185`), Srikar T (`623180`), Abhishek P (`623156` / `623157`)  
> **Supervisor:** Mr. Jayanta Kumar Kar

---

## Overview

Predicting short-horizon financial returns from anonymized market microstructure data is characterized by **near-white-noise signal-to-noise ratios**, **regime non-stationarity**, and severe risk of **look-ahead bias**.

This repository implements an end-to-end, leakage-free quantitative ML pipeline designed for multi-asset tabular financial panels (~2M training rows across 166 symbols and 249 trading days from the [Quadeye Market Data Prediction Challenge](https://www.kaggle.com/competitions/quadeye-market-data-prediction-challenge)):

1. **Memory-Efficient Data Ingestion** — Aggressive `float64 -> float32` and integer downcasting (`int8`/`int16`/`int32`), saving **>50% RAM** (`500 MB -> 236 MB` train; `602 MB -> 284 MB` test).
2. **Temporal Integrity & Imputation** — Strict chronological sorting by `(symbol_id, date_id, time_id)`, `+-inf -> NaN` sanitization, and train-fitted per-symbol median imputation with global fallback.
3. **116 Leak-Free Engineered Features** — Expanding `26` raw anonymized features (`f0`–`f25`) into `116` symbol-isolated, strictly past-only features (`shift(1)` prior to every rolling window).
4. **Purged & Embargoed Walk-Forward Validation** — 4-fold expanding temporal cross-validation with a **2-day purge gap** and **1% embargo zone** to prevent forward-horizon and volatility-regime leakage.
5. **Multi-Model Ensemble** — Combining **Ridge Regression** ($\alpha=10.0$), **LightGBM** (Huber loss, low-SNR early stopping), and **XGBoost** (`hist` tree method) via inverse-RMSE weighting, benchmarked against a classical **ARIMA(2,0,2)** reference.
6. **Explainability, Leakage Ablation & Cost-Aware Trading Simulation** — LightGBM split-gain and TreeSHAP (`n=3,000`), intentional future-shift leakage testing (`f_future = f0.shift(-1)`), volatility-regime MAE clustering, and directional long/short PnL simulation with **15 bps** combined transaction cost + slippage.

---

## Repository Structure

```text
robust-timeseries-financial-prediction/
├── .github/workflows/
│   └── ci.yml                       # Automated pytest CI across Python 3.10–3.12
├── configs/
│   ├── default.yaml                 # Full Quadeye 2M-row pipeline configuration
│   └── demo.yaml                    # Fast synthetic demo configuration
├── data/
│   ├── raw/                         # Place Kaggle train.csv & test.csv here (gitignored)
│   ├── processed/                   # Cached Parquet intermediate artifacts (gitignored)
│   └── synthetic/                   # Synthetic demo data output (gitignored)
├── docs/
│   ├── architecture.md              # Pipeline architecture & layer responsibilities
│   ├── methodology.md               # Mathematical formulation & feature definitions
│   └── results_summary.md           # Empirical Quadeye findings & limitations
├── notebooks/
│   └── 01_exploratory_and_pipeline_walkthrough.ipynb
├── reports/
│   └── figures/                     # Generated RMSE, SHAP, Gain, PnL & MAE plots
├── scripts/
│   ├── generate_synthetic_data.py   # Generates Quadeye-schema synthetic panel data
│   ├── run_pipeline.py              # Main CLI entrypoint (ingest -> features -> CV -> sim)
│   ├── run_leakage_experiment.py    # Reproduces f0.shift(-1) & Random K-Fold ablation
│   └── run_arima_reference.py       # Runs classical ARIMA(2,0,2) univariate benchmark
├── src/rtfp/
│   ├── config/                      # Typed YAML configuration loader (settings.py)
│   ├── data/                        # Memory loader, inf/median cleaner, temporal validator
│   ├── features/                    # Lag, rolling mean/std/Z/skew, interaction & pipeline
│   ├── validation/                  # Purged/embargoed WalkForwardCV & causal leakage checks
│   ├── models/                      # Ridge, LightGBM, XGBoost, ARIMA ref, Inverse-RMSE ensemble
│   ├── evaluation/                  # Metrics, volatility regime breakdown, Gain & TreeSHAP
│   ├── simulation/                  # Sign(y_hat) signals, 15 bps cost model, PnL backtester
│   ├── visualization/               # Publication Matplotlib plotting utilities
│   ├── utils/                       # Logging & dtype downcasting memory helpers
│   └── pipeline.py                  # FinancialPredictionPipeline orchestrator
└── tests/                           # Comprehensive pytest suite verifying zero leakage & math
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/karthikeya-vishnumahanti/robust-timeseries-financial-prediction.git
cd robust-timeseries-financial-prediction

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. Run on Synthetic Demo Data (No Kaggle Download Needed)

```bash
# 1. Generate realistic Quadeye-schema synthetic train/test CSVs
python scripts/generate_synthetic_data.py

# 2. Run the full pipeline (ingestion, 116 features, WFCV, ensemble, SHAP, trading sim, plots)
python scripts/run_pipeline.py --config configs/demo.yaml

# 3. Run the controlled Data Leakage Detection Experiment
python scripts/run_leakage_experiment.py --config configs/demo.yaml

# 4. Run the classical ARIMA(2,0,2) univariate reference
python scripts/run_arima_reference.py --config configs/demo.yaml
```

### 3. Run on Full Kaggle Quadeye Dataset

Download `train.csv` and `test.csv` from the [Quadeye Market Data Prediction Challenge](https://www.kaggle.com/competitions/quadeye-market-data-prediction-challenge), place them in `data/raw/`, and run:

```bash
python scripts/run_pipeline.py --config configs/default.yaml
```

### 4. Run Automated Tests

```bash
pytest
```

---

## Feature Engineering Breakdown (`26 -> 116 Features`)

| Category | Base Columns | Window / Offset | Count | Leakage Safeguard |
|---|---|---|---:|---|
| Raw Microstructure | `f0`–`f25` | — | 26 | Sanitized (`+-inf -> NaN`), per-symbol train median imputed |
| Lag Features | `f0`–`f7` | Offsets `1, 2, 3, 5` | 32 | `groupby(symbol_id).shift(k)` |
| Rolling Mean & Std | `f0`–`f5` | Windows `3, 7, 14, 28` | 48 | `shift(1)` prior to `.rolling(w)` |
| Rolling Z-Score | `f0`–`f3` | Window `7`, clipped `[-10, +10]` | 4 | Past-only $\mu_7, \sigma_7$ |
| Rolling Skewness | `f0`–`f2` | Window `14` | 3 | `shift(1)` prior to `.rolling(14).skew()` |
| Structural / Interaction | `f0`, `f1`, timeline | Window `7` (`f0_vol_proxy`) | 3 | `f0_vol_proxy`, `f0_x_f1`, `temporal_rank` |
| **Total** | | | **116** | **Verified by `assert_no_future_leakage`** |

---

## Key Empirical Findings (Quadeye Benchmark)

| Model | Mean WF RMSE | Std WF RMSE | Best Fold RMSE | Worst Fold RMSE | Ensemble Weight |
|---|---:|---:|---:|---:|---:|
| **Ridge Regression ($\alpha=10$)** | `0.004794` | `0.002959` | `0.002269` | `0.009604` | ~33% |
| **LightGBM (Huber)** | `0.004787` | `0.002947` | `0.002447` | `0.009578` | ~34% |
| **XGBoost (`hist`)** | `0.004882` | `0.002874` | `0.002541` | `0.009582` | ~33% |

- **Model Convergence**: Linear Ridge and LightGBM differ by only `Δ = 0.000007` in mean walk-forward RMSE, confirming that the target ($\sigma = 0.0051$, median $= 0.0$) behaves close to weak-form efficient white noise where models converge toward the conditional mean.
- **Out-of-Fold Signal**: `OOF Pearson Correlation ≈ 0.0300`, driven predominantly by short-horizon momentum features of `f0` (`f0_rm3`, `f0_rs3`, `f0_lag2`, `f0_lag5`, `f0_z7`), confirmed independently by both LightGBM Gain and TreeSHAP.
- **Leakage Ablation**: Injecting a single look-ahead feature (`f_future = f0.shift(-1)`) inflates correlation from `~0.03` to `0.94` ($R^2 \approx 0.88$).
- **Statistical Edge vs. Trading Profitability**: While gross directional PnL is marginally positive (Gross Sharpe ~ `+0.5` to `+1.0`), realistic trading frictions (`10 bps` fee + `5 bps` slippage = `15 bps` per trade at ~`21%` daily turnover) erode gross alpha into a net loss (`Net PnL = -0.0413`).

---

## License

Released under the [MIT License](LICENSE).
