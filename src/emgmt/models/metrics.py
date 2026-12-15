"""Forecast evaluation metrics: WAPE, sMAPE, and bias (Hard Rule 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Weighted Absolute Percentage Error: sum(|y_true - y_pred|) / sum(|y_true|)."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    denom = float(np.sum(np.abs(yt[mask])))
    if denom <= 1e-9:
        err = float(np.sum(np.abs(yt[mask] - yp[mask])))
        return 0.0 if err <= 1e-9 else float("nan")
    return float(np.sum(np.abs(yt[mask] - yp[mask])) / denom)


def smape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Symmetric Mean Absolute Percentage Error (range [0, 2], 0/0 treated as 0)."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    yt_m, yp_m = yt[mask], yp[mask]
    denom = np.abs(yt_m) + np.abs(yp_m)
    num = 2.0 * np.abs(yp_m - yt_m)
    ratios = np.where(denom > 1e-9, num / np.maximum(denom, 1e-9), 0.0)
    return float(np.mean(ratios))


def relative_bias(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Relative bias: sum(y_pred - y_true) / sum(|y_true|). Positive = over-prediction."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    denom = float(np.sum(np.abs(yt[mask])))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(yp[mask] - yt[mask]) / denom)


def mean_bias(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean signed error in original units (W): mean(y_pred - y_true)."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.mean(yp[mask] - yt[mask]))


def compute_all_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute WAPE, sMAPE, relative bias, and mean bias (W) on valid finite pairs."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return {
        "n_samples": int(mask.sum()),
        "wape": wape(yt[mask], yp[mask]),
        "smape": smape(yt[mask], yp[mask]),
        "bias": relative_bias(yt[mask], yp[mask]),
        "mean_bias_w": mean_bias(yt[mask], yp[mask]),
    }
