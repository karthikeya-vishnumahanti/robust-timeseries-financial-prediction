"""Tests for Ridge, LightGBM, XGBoost models and InverseRMSEEnsemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtfp.data.validator import sort_chronologically
from rtfp.features.pipeline import FeaturePipeline
from rtfp.models.ensemble import InverseRMSEEnsemble
from rtfp.models.lgbm_model import LightGBMModel
from rtfp.models.ridge_model import RidgeBaseline
from rtfp.models.xgb_model import XGBoostModel


def test_models_fit_and_predict_shapes(synthetic_panel_df: pd.DataFrame) -> None:
    df = sort_chronologically(synthetic_panel_df)
    df, feature_cols = FeaturePipeline(n_raw_features=26).transform(df)

    split = int(len(df) * 0.7)
    X_tr, y_tr = df[feature_cols].iloc[:split], df["y"].iloc[:split]
    X_va, y_va = df[feature_cols].iloc[split:], df["y"].iloc[split:]

    models = [
        RidgeBaseline(alpha=10.0),
        LightGBMModel(params={"n_estimators": 20, "early_stopping_rounds": 5}),
        XGBoostModel(params={"n_estimators": 20, "early_stopping_rounds": 5, "max_depth": 3}),
    ]
    for model in models:
        model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        preds = model.predict(X_va)
        assert preds.shape == (len(X_va),)
        assert np.isfinite(preds).all()


def test_inverse_rmse_ensemble_weights_and_combine() -> None:
    ens = InverseRMSEEnsemble()
    weights = ens.fit_weights({"Ridge": 0.0048, "LightGBM": 0.0047, "XGBoost": 0.0049})

    assert pytest.approx(sum(weights.values()), rel=1e-6) == 1.0
    assert weights["LightGBM"] > weights["Ridge"] > weights["XGBoost"]

    blended = ens.combine(
        {
            "Ridge": np.array([1.0, 2.0]),
            "LightGBM": np.array([2.0, 4.0]),
            "XGBoost": np.array([0.0, 0.0]),
        }
    )
    expected = weights["Ridge"] * np.array([1.0, 2.0]) + weights["LightGBM"] * np.array([2.0, 4.0])
    assert np.allclose(blended, expected)
