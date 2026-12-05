"""Secondary XGBoost model with histogram binning and level-wise regularization."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from rtfp.models.base import BaseModel


class XGBoostModel(BaseModel):
    """Level-wise gradient boosting providing complementary variance reduction vs LightGBM."""

    name = "XGBoost"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        defaults: Dict[str, Any] = {
            "tree_method": "hist",
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_estimators": 2000,
            "min_child_weight": 20,
            "early_stopping_rounds": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "rmse",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
        }
        if params:
            defaults.update(params)

        self.early_stopping_rounds = defaults.get("early_stopping_rounds", 200)
        self.params = defaults
        self.model: Optional[xgb.XGBRegressor] = None

    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "XGBoostModel":
        fit_params = dict(self.params)
        if X_val is None or y_val is None:
            fit_params.pop("early_stopping_rounds", None)
            self.model = xgb.XGBRegressor(**fit_params)
            self.model.fit(X_train, y_train, verbose=False)
        else:
            self.model = xgb.XGBRegressor(**fit_params)
            self.model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostModel must be fitted before predict().")
        return np.asarray(self.model.predict(X), dtype=np.float64)
