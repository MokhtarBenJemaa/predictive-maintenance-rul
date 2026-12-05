"""Evaluation metrics for RUL predictions (numpy, no clamping: these are the official numbers)."""
import numpy as np


def nasa_score(pred, true):
    """NASA/PHM08 score with d = pred - true: exp(-d/13)-1 for early (d<0), exp(d/10)-1 for late (d>=0)."""
    d = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def rul_metrics(pred, true):
    """RMSE, MAE, NASA score plus a few readable error summaries."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    d = pred - true
    return {
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "mae": float(np.mean(np.abs(d))),
        "nasa": nasa_score(pred, true),
        "bias": float(np.mean(d)),
        "late_pct": float(np.mean(d > 0) * 100),
        "within_10_pct": float(np.mean(np.abs(d) <= 10) * 100),
        "within_20_pct": float(np.mean(np.abs(d) <= 20) * 100),
        "max_abs_error": float(np.max(np.abs(d))),
        "n": int(len(d)),
    }
