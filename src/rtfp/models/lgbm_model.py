"""Primary LightGBM model with Huber loss and low-SNR early-stopping tuning."""

from __future__ import annotations

from typing import Any, Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtfp.models.base import BaseModel


class LightGBMModel(BaseModel):
    """Leaf-wise gradient boosted decision trees tuned for low-SNR financial returns."""

    name = "LightGBM"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        defaults: Dict[str, Any] = {
            "objective": "huber",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "n_estimators": 2000,
            "min_child_samples": 20,
            "early_stopping_rounds": 200,
            "min_delta": 1.0e-7,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
        }
        if params:
            defaults.update(params)

        self.early_stopping_rounds = int(defaults.pop("early_stopping_rounds", 200))
        self.min_delta = float(defaults.pop("min_delta", 1.0e-7))
        self.params = defaults
        self.model = lgb.LGBMRegressor(**self.params)

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "LightGBMModel":
        if X_val is not None and y_val is not None and self.early_stopping_rounds > 0:
            try:
                cb = lgb.early_stopping(
                    stopping_rounds=self.early_stopping_rounds,
                    min_delta=self.min_delta,
                    verbose=False,
                )
            except TypeError:
                cb = lgb.early_stopping(
                    stopping_rounds=self.early_stopping_rounds,
                    verbose=False,
                )
            self.model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="rmse",
                callbacks=[cb],
            )
        else:
            self.model.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=np.float64)
