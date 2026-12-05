"""Tests confirming automated leakage checks detect future-shift contamination."""

from __future__ import annotations

import pandas as pd
import pytest

from rtfp.data.validator import sort_chronologically
from rtfp.features.pipeline import FeaturePipeline
from rtfp.validation.leakage_checks import assert_no_future_leakage, run_leakage_ablation


def test_assert_no_future_leakage_catches_shift_minus_one(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)

    def leaky_transform(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        out["f_future"] = out.groupby("symbol_id", sort=False)["f0"].shift(-1).fillna(0.0)
        return out

    with pytest.raises(AssertionError, match="Look-ahead leakage detected"):
        assert_no_future_leakage(leaky_transform, df=df, feature_cols=["f_future"])


def test_leakage_ablation_runs_cleanly(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)
    df, feature_cols = FeaturePipeline(n_raw_features=26).transform(df)
    res = run_leakage_ablation(df, feature_cols=feature_cols, n_splits=3, purge_days=2)
    assert res.clean_wf_rmse > 0.0
    assert res.future_leak_rmse > 0.0
