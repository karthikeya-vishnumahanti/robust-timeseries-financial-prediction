# Methodology & Mathematical Formulation

## 1. Memory-Efficient Ingestion

The Quadeye Market Data Prediction Challenge dataset exceeds 1.1 GB across `train.csv` (~2M rows, 31 columns) and `test.csv` (~2.51M rows, 30 columns). Downcasting `float64` to `float32` and integer IDs to `int8`/`int16`/`int32` shrinks RAM usage by over 50%:

| Split | Raw RAM (64-bit) | Downcasted RAM | Reduction |
|---|---:|---:|---:|
| `train.csv` | ~500 MB | 236 MB | 52.8% |
| `test.csv` | ~602 MB | 284 MB | 52.8% |

## 2. Feature Engineering (26 -> 116 Features)

Given symbol-ordered observations $(s, d, \tau)$:

- **32 Lag Features**: $f_i(t - k)$ for $i \in \{0..7\}$ and $k \in \{1, 2, 3, 5\}$ within each `symbol_id`.
- **48 Rolling Mean & Std**: Past-only rolling mean and standard deviation over $w \in \{3, 7, 14, 28\}$ for $i \in \{0..5\}$, computed after `shift(1)`.
- **4 Rolling Z-Scores**: $Z_i(t) = \text{clip}\left(\frac{f_i(t) - \mu_{7, \text{past}}}{\sigma_{7, \text{past}}}, -10, 10\right)$ for $i \in \{0..3\}$.
- **3 Rolling Skewness**: 14-period past-only skewness for $i \in \{0..2\}$ capturing tail-risk asymmetry.
- **3 Structural Features**:
  - `f0_vol_proxy`: 7-period past rolling std of $f_0$ (proxy for local volatility without using target $y$).
  - `f0_x_f1`: Multiplicative cross-feature interaction $f_0 \cdot f_1$.
  - `temporal_rank`: Normalized position $\in [0, 1]$ within each symbol's timeline.

## 3. Purged & Embargoed Walk-Forward Validation

Across the 249 training dates (`date_id` 1–249), expanding folds maintain strict temporal precedence:

- **Purge zone (2 days)**: Removed between `train_end` and `val_start` to prevent forward-horizon target overlap.
- **Embargo zone (1% of dates)**: Excluded immediately following prior validation windows in subsequent folds to prevent serial volatility-regime leakage.

## 4. Low-SNR Model Configuration & Inverse-RMSE Ensemble

Because short-horizon returns have standard deviation $\sigma_y \approx 0.0051$ and median $0.0000$ ($\ge 50\%$ zeros), gradient boosting trees require low-SNR tuning (`min_child_samples=20`, early stopping `min_delta=1e-7`, `patience=200`). Model weights are assigned analytically as:

$$w_m = \frac{1 / \text{RMSE}_m}{\sum_{k} (1 / \text{RMSE}_k)}$$

## 5. Cost-Aware Trading Simulation

Predictions are mapped to directional long/short positions $s_t = \text{sign}(\hat{y}_t) \in \{-1, 0, +1\}$. Each portfolio rebalance incurs:

- **Transaction cost**: 10 bps ($0.0010$)
- **Market-impact slippage**: 5 bps ($0.0005$)
- **Combined one-way cost**: 15 bps ($0.0015$)
