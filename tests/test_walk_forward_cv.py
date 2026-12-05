"""Tests for purged and embargoed WalkForwardCV splitter."""

from __future__ import annotations

import pandas as pd

from rtfp.data.validator import sort_chronologically
from rtfp.validation.leakage_checks import assert_split_temporal_safety
from rtfp.validation.walk_forward import WalkForwardCV


def test_walk_forward_cv_purge_and_expanding_folds(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)
    cv = WalkForwardCV(n_splits=4, purge_days=2, embargo_pct=0.05)

    folds = list(cv.split(df))
    assert len(folds) == 4

    prev_val_end = -1
    for tr_idx, va_idx, meta in folds:
        assert len(tr_idx) > 0
        assert len(va_idx) > 0
        assert set(tr_idx).isdisjoint(set(va_idx))
        assert_split_temporal_safety(df, tr_idx, va_idx, purge_days=2)
        assert meta.val_start_date > prev_val_end
        prev_val_end = meta.val_end_date
        if meta.fold_id > 2:
            assert meta.n_embargoed_dates >= 1
