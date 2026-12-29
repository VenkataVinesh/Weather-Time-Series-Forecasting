"""Split conformal prediction intervals from absolute residuals, in plain NumPy."""
from __future__ import annotations

import numpy as np


def conformal_quantile(y_cal: np.ndarray, pred_cal: np.ndarray, alpha: float = 0.1) -> float:
    """Half-width q such that pred ± q targets 1 - alpha coverage.

    q is the k-th smallest absolute calibration residual, k = ceil((n + 1) * (1 - alpha)).
    It is infinite when there are too few calibration points for that level.
    """
    scores = np.sort(np.abs(np.asarray(y_cal) - np.asarray(pred_cal)))
    n = len(scores)
    k = int(np.ceil(round((n + 1) * (1 - alpha), 8)))  # round so float error cannot bump k up by one
    return float(scores[k - 1]) if k <= n else float("inf")


def coverage(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    """Share of targets inside pred ± q."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred)) <= q))
