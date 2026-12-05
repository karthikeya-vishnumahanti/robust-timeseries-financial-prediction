"""Tests for memory downcasting, inf/NaN imputation, and temporal sorting validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtfp.data.cleaner import DataCleaner
from rtfp.data.validator import sort_chronologically, validate_temporal_integrity
from rtfp.utils.memory import downcast_dataframe


def test_downcast_reduces_memory() -> None:
    df = pd.DataFrame(
        {
            "Id": np.arange(1000, dtype=np.int64),
            "symbol_id": np.zeros(1000, dtype=np.int64),
            "f0": np.linspace(0.0, 1.0, 1000, dtype=np.float64),
            "f1": np.linspace(-1.0, 1.0, 1000, dtype=np.float64),
        }
    )
    downcasted, before_mb, after_mb = downcast_dataframe(df, copy=True)
    assert after_mb < before_mb
    assert downcasted["f0"].dtype == np.float32
    assert downcasted["symbol_id"].dtype == np.int8


def test_sort_and_validate_temporal_integrity(synthetic_panel_df: pd.DataFrame) -> None:
    # Unsorted input should fail temporal integrity check
    with pytest.raises(ValueError):
        validate_temporal_integrity(synthetic_panel_df)

    sorted_df = sort_chronologically(synthetic_panel_df)
    issues = validate_temporal_integrity(sorted_df)
    assert issues == []


def test_data_cleaner_handles_inf_and_per_symbol_medians() -> None:
    train = pd.DataFrame(
        {
            "symbol_id": [0, 0, 0, 1, 1],
            "f0": [10.0, 20.0, np.inf, 100.0, np.nan],
            "f1": [np.nan, np.nan, np.nan, 4.0, 6.0],
        }
    )
    test = pd.DataFrame(
        {
            "symbol_id": [0, 99],  # symbol 99 unseen in train -> global median fallback
            "f0": [np.nan, -np.inf],
            "f1": [np.nan, np.nan],
        }
    )
    cleaner = DataCleaner(symbol_col="symbol_id")
    cleaned_train = cleaner.fit_transform(train, ["f0", "f1"])
    cleaned_test = cleaner.transform(test)

    assert not cleaned_train[["f0", "f1"]].isna().any().any()
    assert not cleaned_test[["f0", "f1"]].isna().any().any()
    # Symbol 0 median of [10, 20] is 15.0; Symbol 1 median of [100] is 100.0
    assert np.isclose(cleaned_train.loc[2, "f0"], 15.0)
    assert np.isclose(cleaned_train.loc[4, "f0"], 100.0)
    assert np.isclose(cleaned_test.loc[0, "f0"], 15.0)
    # Global median of [10, 20, 100] is 20.0
    assert np.isclose(cleaned_test.loc[1, "f0"], 20.0)
