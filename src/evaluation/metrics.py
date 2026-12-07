"""Regression metrics, split conformal prediction intervals, and residual analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and bias on actual vs predicted arrays."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    bias = float(np.mean(y_p - y_t))
    return {"mae": mae, "rmse": rmse, "r2": r2, "bias": bias}


def calibrate_conformal_quantile(
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute finite-sample split conformal nonconformity quantile on validation residuals.

    Provides distribution-free marginal coverage >= 1 - alpha (e.g. 90% for alpha=0.10).
    """
    abs_res = np.abs(np.asarray(y_val_true, dtype=float) - np.asarray(y_val_pred, dtype=float))
    n = len(abs_res)
    if n == 0:
        return 0.0
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(abs_res, q_level, method="higher" if hasattr(np, "quantile") else "linear"))


def evaluate_interval_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    half_width: float,
    lower_clip: float | None = None,
    upper_clip: float | None = None,
) -> dict[str, Any]:
    """Evaluate empirical coverage and average interval width on held-out test set."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    lo = y_p - half_width
    hi = y_p + half_width
    if lower_clip is not None:
        lo = np.maximum(lo, lower_clip)
    if upper_clip is not None:
        hi = np.minimum(hi, upper_clip)
    covered = (y_t >= lo) & (y_t <= hi)
    return {
        "empirical_coverage": float(np.mean(covered)),
        "mean_interval_width": float(np.mean(hi - lo)),
        "half_width": float(half_width),
    }
