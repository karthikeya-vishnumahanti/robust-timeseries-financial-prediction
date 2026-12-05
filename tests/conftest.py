"""Shared pytest fixtures for RTFP unit and integration tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_panel_df() -> pd.DataFrame:
    """Create a compact multi-symbol financial panel (6 symbols x 40 dates x 6 slots = 1440 rows)."""
    rng = np.random.default_rng(42)
    symbols = 6
    n_dates = 40
    slots = 6
    n_raw = 26

    chunks = []
    row_id = 1
    for sym in range(symbols):
        n_obs = n_dates * slots
        dates = np.repeat(np.arange(1, n_dates + 1, dtype=np.int16), slots)
        times = np.tile(np.arange(1, slots + 1, dtype=np.int16), n_dates)

        f0 = rng.normal(0.0, 1.0, size=n_obs).astype(np.float32)
        part = pd.DataFrame(
            {
                "Id": np.arange(row_id, row_id + n_obs, dtype=np.int32),
                "date_id": dates,
                "time_id": times,
                "symbol_id": np.full(n_obs, sym, dtype=np.int16),
                "f0": f0,
            }
        )
        for j in range(1, n_raw):
            part[f"f{j}"] = rng.normal(0.0, 1.0, size=n_obs).astype(np.float32)

        past_f0 = np.roll(f0, 1)
        past_f0[0] = 0.0
        part["y"] = (0.001 * past_f0 + rng.normal(0.0, 0.005, size=n_obs)).astype(np.float32)
        row_id += n_obs
        chunks.append(part)

    df = pd.concat(chunks, ignore_index=True)
    # Shuffle rows to ensure sorting steps are always tested
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)
