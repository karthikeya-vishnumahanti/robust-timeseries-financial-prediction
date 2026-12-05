"""Tests for the 116-feature pipeline, symbol isolation, and causal invariance."""

from __future__ import annotations

import pandas as pd

from rtfp.data.validator import sort_chronologically
from rtfp.features.pipeline import FeaturePipeline
from rtfp.validation.leakage_checks import assert_no_future_leakage


def test_feature_pipeline_produces_exact_116_features(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)
    pipe = FeaturePipeline(n_raw_features=26)
    featured_df, feature_cols = pipe.transform(df)

    assert len(feature_cols) == 116
    assert len(set(feature_cols)) == 116
    assert not featured_df[feature_cols].isna().any().any()


def test_feature_pipeline_has_zero_lookahead_leakage(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)
    pipe = FeaturePipeline(n_raw_features=26)
    _, feature_cols = pipe.transform(df)

    assert_no_future_leakage(
        transform_fn=lambda d: pipe.transform(d)[0],
        df=df,
        feature_cols=feature_cols,
        cutoff_fraction=0.6,
    )


def test_feature_pipeline_is_symbol_isolated(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)
    pipe = FeaturePipeline(n_raw_features=26)
    base_df, feature_cols = pipe.transform(df)

    modified = df.copy()
    modified.loc[modified["symbol_id"] == 1, "f0"] += 999.0
    mod_df, _ = pipe.transform(modified)

    sym0_mask = df["symbol_id"] == 0
    pd.testing.assert_frame_equal(
        base_df.loc[sym0_mask, feature_cols].reset_index(drop=True),
        mod_df.loc[sym0_mask, feature_cols].reset_index(drop=True),
    )
