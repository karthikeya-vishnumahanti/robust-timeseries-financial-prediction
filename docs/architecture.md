# System Architecture

## End-to-End Pipeline Flow

```text
Raw Dataset (train.csv / test.csv)
  │
  ▼
[1. Data Layer]  src/rtfp/data/
  ├── loader.py      : float64 -> float32 + int8/16/32 downcasting (>50% RAM savings)
  ├── validator.py   : Multi-level sort (symbol_id, date_id, time_id) & integrity checks
  └── cleaner.py     : +-inf -> NaN; train-fitted per-symbol median imputation + global fallback
  │
  ▼
[2. Feature Layer]  src/rtfp/features/  (26 Raw -> 116 Leak-Free Features)
  ├── lag_features.py         : 32 lags (f0-f7 @ offsets 1, 2, 3, 5)
  ├── rolling_features.py     : 48 rolling mean/std (f0-f5 @ windows 3, 7, 14, 28)
  │                             4 rolling Z-scores (f0-f3 @ window 7, clipped [-10, +10])
  │                             3 rolling skewness (f0-f2 @ window 14)
  └── interaction_features.py : f0_vol_proxy, f0_x_f1 interaction, normalized temporal_rank
  │
  ▼
[3. Validation Layer]  src/rtfp/validation/
  ├── walk_forward.py   : 4-fold expanding WFCV with 2-day purge & 1% embargo
  └── leakage_checks.py : Causal invariance tests & shift(-1) ablation experiment
  │
  ▼
[4. Modeling & Ensemble Layer]  src/rtfp/models/
  ├── ridge_model.py     : L2 Ridge (alpha=10.0) + per-fold StandardScaler
  ├── lgbm_model.py      : LightGBM (Huber objective, min_child_samples=20, delta=1e-7)
  ├── xgb_model.py       : XGBoost (hist tree method, level-wise regularization)
  ├── arima_reference.py : Classical ARIMA(2,0,2) univariate pedagogical baseline
  └── ensemble.py        : Inverse-RMSE weighted blend w_m = (1/RMSE_m) / sum(1/RMSE_k)
  │
  ▼
[5. Evaluation, Explainability & Trading Simulation]
  ├── evaluation/explainability.py : LightGBM Gain & TreeSHAP (3,000-row sample)
  ├── evaluation/regime_analysis.py: Symbol MAE vs variance & High/Low volatility regimes
  ├── simulation/backtester.py     : signal_t = sign(y_hat_t), 15 bps total cost/slippage
  └── visualization/plots.py       : RMSE, Gain, SHAP, Cumulative PnL, Daily MAE plots
```

## Design Principles

1. **Zero Look-Ahead Bias**: Every rolling feature applies `shift(1)` inside `groupby(symbol_id)` before computing window aggregations.
2. **Test-Safe Symmetry**: `DataCleaner` fits medians strictly on training data; `FeaturePipeline` operates identically on train and test panels without touching `y`.
3. **Strict Temporal Splitting**: `WalkForwardCV` separates train and validation windows by a 2-day purge gap and removes an embargo window after prior validation folds.
