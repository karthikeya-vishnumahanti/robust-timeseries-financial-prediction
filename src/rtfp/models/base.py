"""Abstract base interface for walk-forward tabular financial models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Unified interface for regression models trained inside WalkForwardCV."""

    name: str = "base_model"

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[pd.Series | np.ndarray] = None,
    ) -> "BaseModel":
        """Fit model parameters on training fold (with optional validation early-stopping)."""

    @abstractmethod
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate continuous return forecasts."""
