"""L2-regularized Ridge Regression baseline with strict per-fold StandardScaler."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rtfp.models.base import BaseModel


class RidgeBaseline(BaseModel):
    """Linear baseline model (`alpha=10.0`) setting the empirical performance floor."""

    name = "Ridge"

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha)),
            ]
        )

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "RidgeBaseline":
        self.pipeline.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(self.pipeline.predict(X), dtype=np.float64)
