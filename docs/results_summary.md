# Empirical Results & Key Findings (Quadeye Benchmark)

## 1. Walk-Forward RMSE Comparison

| Model | Mean WF RMSE | Std WF RMSE | Best Fold RMSE | Worst Fold RMSE | Ensemble Weight |
|---|---:|---:|---:|---:|---:|
| **Ridge Regression ($\alpha=10$)** | 0.004794 | 0.002959 | 0.002269 | 0.009604 | ~0.33 |
| **LightGBM (Huber)** | 0.004787 | 0.002947 | 0.002447 | 0.009578 | ~0.34 |
| **XGBoost (`hist`)** | 0.004882 | 0.002874 | 0.002541 | 0.009582 | ~0.33 |
| **ARIMA(2,0,2)** *(300-obs ref)* | N/A | N/A | N/A | N/A | — |

- **OOF Pearson Correlation**: `0.0300` (confirms weak but genuine short-horizon signal).
- **Fold Variance**: $\pm 0.003$ ($\sim 60\%$ of mean RMSE), driven by market regime non-stationarity.
- **Model Convergence Insight**: Ridge and LightGBM differ by only $\Delta = 0.000007$ in mean RMSE, indicating that near-white-noise microstructure data causes both linear and tree models to converge toward the conditional mean.

## 2. Explainability (LightGBM Gain & SHAP on $n=3{,}000$)

Both split-gain importance and TreeSHAP independently highlight rolling means and lags of `f0` (`f0_rm3`, `f0_rs3`, `f0_lag2`, `f0_lag5`, `f0_z7`, `f2_rm3`) alongside raw features `f18`, `f15`, and `f3`, confirming short-horizon momentum as the primary recoverable mechanism.

## 3. Data Leakage Experiment

| Setup | Observed Metric | Interpretation |
|---|---|---|
| Clean Walk-Forward Pipeline | OOF Correlation $\approx 0.03$ | Realistic out-of-sample predictive edge |
| Intentional Future Shift (`f_future = f0.shift(-1)`) | Correlation $= 0.94$, $R^2 \approx 0.88$ | Severe look-ahead illusion |

## 4. Trading Simulation & Limitations

- **Gross Performance**: Slightly positive cumulative PnL, annualised Sharpe $\approx +0.5$ to $+1.0$.
- **Net Performance (after 15 bps cost/slippage @ ~21% daily turnover)**: Net PnL $= -0.0413$, Net Sharpe $= -50.203$ over the limited OOF window.
- **Takeaway**: Statistical RMSE edge does not guarantee economic profitability without confidence-weighted position sizing and turnover control.
