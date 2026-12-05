"""Inverse-RMSE weighted ensemble with strict OOF index alignment."""

from __future__ import annotations

from typing import Dict

import numpy as np

from rtfp.utils.logging import get_logger

logger = get_logger(__name__)


class InverseRMSEEnsemble:
    """Combines model forecasts via inverse-RMSE weights: w_m = (1 / RMSE_m) / sum_k(1 / RMSE_k)."""

    def __init__(self) -> None:
        self.weights_: Dict[str, float] = {}

    def fit_weights(self, model_rmses: Dict[str, float]) -> Dict[str, float]:
        """Compute normalized inverse-RMSE weights from mean walk-forward RMSE values."""
        if not model_rmses:
            raise ValueError("model_rmses cannot be empty.")

        inv_scores: Dict[str, float] = {}
        for name, rmse in model_rmses.items():
            if rmse <= 0.0:
                raise ValueError(f"RMSE for '{name}' must be positive, got {rmse}.")
            inv_scores[name] = 1.0 / float(rmse)

        total_inv = sum(inv_scores.values())
        self.weights_ = {name: val / total_inv for name, val in inv_scores.items()}
        logger.info(
            "Ensemble weights (inverse-RMSE): %s",
            ", ".join(f"{k}={v:.4f}" for k, v in self.weights_.items()),
        )
        return dict(self.weights_)

    def combine(self, predictions_by_model: Dict[str, np.ndarray]) -> np.ndarray:
        """Compute weighted average forecast over strictly aligned prediction arrays."""
        if not self.weights_:
            raise RuntimeError("Call fit_weights() before combine().")

        missing = [k for k in self.weights_ if k not in predictions_by_model]
        if missing:
            raise KeyError(f"Missing predictions for models: {missing}")

        shapes = {np.asarray(arr).shape for arr in predictions_by_model.values()}
        if len(shapes) != 1:
            raise ValueError(f"All model prediction arrays must have identical shape; got {shapes}.")

        blended = np.zeros_like(np.asarray(next(iter(predictions_by_model.values())), dtype=np.float64))
        for name, weight in self.weights_.items():
            blended += weight * np.asarray(predictions_by_model[name], dtype=np.float64)
        return blended
