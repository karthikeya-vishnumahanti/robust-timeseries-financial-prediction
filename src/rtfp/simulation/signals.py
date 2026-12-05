"""Directional trading signal construction."""

from __future__ import annotations

import numpy as np


def generate_directional_signals(y_pred: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Convert continuous return forecasts into directional signals in {-1, 0, +1}.

    With `threshold=0.0`, implements `signal_t = sign(y_hat_t)`.
    """
    preds = np.asarray(y_pred, dtype=np.float64)
    if threshold <= 0.0:
        return np.sign(preds)

    signals = np.zeros_like(preds)
    signals[preds > threshold] = 1.0
    signals[preds < -threshold] = -1.0
    return signals
