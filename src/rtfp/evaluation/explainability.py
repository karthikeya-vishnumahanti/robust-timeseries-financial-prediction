"""Feature importance (LightGBM Gain) and TreeSHAP explainability."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


def compute_lgbm_gain_importance(
    model: object,
    feature_names: List[str],
    top_k: int = 20,
) -> pd.DataFrame:
    """Extract sorted LightGBM split-gain importance table."""
    booster = getattr(model, "booster_", None)
    if booster is not None:
        gains = booster.feature_importance(importance_type="gain")
    elif hasattr(model, "feature_importances_"):
        gains = np.asarray(model.feature_importances_, dtype=np.float64)
    else:
        raise TypeError("Model does not expose LightGBM booster_ or feature_importances_.")

    df = pd.DataFrame({"feature": feature_names, "gain": gains})
    df = df.sort_values("gain", ascending=False).head(top_k).reset_index(drop=True)
    return df


def compute_shap_importance(
    model: object,
    X_df: pd.DataFrame,
    sample_size: int = 3000,
    top_k: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute Mean |SHAP| feature importance on a tractable subsample (default n=3,000)."""
    import shap

    if len(X_df) > sample_size:
        X_sample = X_df.sample(n=sample_size, random_state=random_state)
    else:
        X_sample = X_df

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    mean_abs_shap = np.mean(np.abs(np.asarray(shap_values, dtype=np.float64)), axis=0)
    df = pd.DataFrame({"feature": list(X_sample.columns), "mean_abs_shap": mean_abs_shap})
    df = df.sort_values("mean_abs_shap", ascending=False).head(top_k).reset_index(drop=True)
    logger.info("Computed TreeSHAP importance on %d rows (top feature: %s).", len(X_sample), df.iloc[0]["feature"])
    return df
