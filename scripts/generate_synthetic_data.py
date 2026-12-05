"""Generate realistic Quadeye-schema synthetic market microstructure data for demo & testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_market_data(
    n_symbols: int = 12,
    n_train_days: int = 80,
    n_test_days: int = 20,
    slots_per_day: int = 10,
    n_features: int = 26,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic multi-symbol panel matching Quadeye schema and noise profile."""
    rng = np.random.default_rng(seed)

    def _build_split(start_date: int, n_days: int, id_offset: int, include_y: bool) -> pd.DataFrame:
        rows = []
        row_id = id_offset
        for sym in range(n_symbols):
            sym_vol = rng.uniform(0.6, 1.5)
            n_obs = n_days * slots_per_day

            # Generate causal microstructure state f0[t] and forward return y[t] (realized at t+1)
            f0 = np.zeros(n_obs, dtype=np.float32)
            y_arr = np.zeros(n_obs, dtype=np.float32)
            f18 = rng.normal(0.0, 0.8, size=n_obs).astype(np.float32)
            eps0 = rng.normal(0.0, 0.25 * sym_vol, size=n_obs)
            noise_y = rng.standard_t(df=4, size=n_obs) * 0.004 * sym_vol
            zero_mask = rng.random(n_obs) < 0.50

            for t in range(n_obs):
                if t > 0:
                    # f0[t] reflects prior state and prior realized return y[t-1] (strictly causal)
                    f0[t] = np.float32(0.55 * f0[t - 1] + 180.0 * y_arr[t - 1] + eps0[t])
                if include_y:
                    past_f0 = f0[t - 1] if t > 0 else 0.0
                    raw_y = 0.0005 * past_f0 + 0.0004 * f18[t] + noise_y[t]
                    y_arr[t] = 0.0 if zero_mask[t] else np.float32(raw_y)

            features = np.zeros((n_obs, n_features), dtype=np.float32)
            features[:, 0] = f0
            for j in range(1, n_features):
                if j == 18:
                    features[:, j] = f18
                else:
                    corr_weight = 0.25 if j in (1, 3, 15) else 0.05
                    features[:, j] = corr_weight * f0 + rng.normal(0.0, 0.8, size=n_obs)

            dates = np.repeat(np.arange(start_date, start_date + n_days, dtype=np.int16), slots_per_day)
            times = np.tile(np.arange(1, slots_per_day + 1, dtype=np.int16), n_days)

            part = pd.DataFrame(
                {
                    "Id": np.arange(row_id, row_id + n_obs, dtype=np.int32),
                    "date_id": dates,
                    "time_id": times,
                    "symbol_id": np.full(n_obs, sym, dtype=np.int16),
                }
            )
            for j in range(n_features):
                part[f"f{j}"] = features[:, j]

            if include_y:
                part["y"] = y_arr

            row_id += n_obs
            rows.append(part)

        df = pd.concat(rows, ignore_index=True)
        # Inject <3% missingness in f12 and rare inf to test DataCleaner
        nan_mask = rng.random(len(df)) < 0.025
        df.loc[nan_mask, "f12"] = np.nan
        df.loc[0, "f5"] = np.inf
        # Shuffle rows to verify chronological sorting step restores strict order
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return df

    train_df = _build_split(1, n_train_days, id_offset=1, include_y=True)
    test_df = _build_split(n_train_days + 1, n_test_days, id_offset=len(train_df) + 1, include_y=False)
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo dataset for RTFP.")
    parser.add_argument("--out-dir", type=str, default="data/synthetic")
    parser.add_argument("--n-symbols", type=int, default=12)
    parser.add_argument("--n-train-days", type=int, default=80)
    parser.add_argument("--n-test-days", type=int, default=20)
    parser.add_argument("--slots-per-day", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = generate_synthetic_market_data(
        n_symbols=args.n_symbols,
        n_train_days=args.n_train_days,
        n_test_days=args.n_test_days,
        slots_per_day=args.slots_per_day,
        seed=args.seed,
    )
    train_path = out_dir / "train_demo.csv"
    test_path = out_dir / "test_demo.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Generated synthetic train ({len(train_df)} rows) -> {train_path}")
    print(f"Generated synthetic test  ({len(test_df)} rows) -> {test_path}")


if __name__ == "__main__":
    main()
