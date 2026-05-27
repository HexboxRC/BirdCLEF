from __future__ import annotations

import numpy as np


def temporal_smooth(preds: np.ndarray, kernel_size: int = 1) -> np.ndarray:
    if kernel_size <= 1:
        return preds
    pad = kernel_size // 2
    padded = np.pad(preds, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(preds, dtype=np.float32)
    for i in range(preds.shape[0]):
        out[i] = padded[i : i + kernel_size].mean(axis=0)
    return out


def apply_thresholds(
    preds: np.ndarray,
    global_threshold: float | None = None,
    class_thresholds: np.ndarray | None = None,
    low_value: float = 0.0,
) -> np.ndarray:
    if global_threshold is None and class_thresholds is None:
        return preds
    thresholds = class_thresholds if class_thresholds is not None else global_threshold
    out = preds.copy()
    out[out < thresholds] = low_value
    return out


def blend_with_priors(preds: np.ndarray, priors: np.ndarray | None, alpha: float = 0.0) -> np.ndarray:
    if priors is None or alpha <= 0:
        return preds
    priors = np.asarray(priors, dtype=np.float32).reshape(1, -1)
    return (1 - alpha) * preds + alpha * priors

