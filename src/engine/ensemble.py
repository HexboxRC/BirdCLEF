from __future__ import annotations

import numpy as np


def _clip_probs(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 1e-6, 1 - 1e-6)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    probs = _clip_probs(probs)
    return np.log(probs / (1 - probs))


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def rank_average(predictions: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    from scipy.stats import rankdata

    weights_arr = np.asarray(weights or [1.0] * len(predictions), dtype=np.float64)
    weights_arr = weights_arr / weights_arr.sum()
    out = np.zeros_like(predictions[0], dtype=np.float64)
    for pred, weight in zip(predictions, weights_arr):
        ranks = np.zeros_like(pred, dtype=np.float64)
        for j in range(pred.shape[1]):
            ranks[:, j] = rankdata(pred[:, j], method="average") / pred.shape[0]
        out += weight * ranks
    return out.astype(np.float32)


def ensemble_predictions(
    predictions: list[np.ndarray],
    weights: list[float] | None = None,
    method: str = "logit",
) -> np.ndarray:
    if len(predictions) == 1:
        return predictions[0]
    weights_arr = np.asarray(weights or [1.0] * len(predictions), dtype=np.float64)
    weights_arr = weights_arr / weights_arr.sum()
    method = method.lower()
    if method == "mean":
        out = sum(w * p for w, p in zip(weights_arr, predictions))
        return out.astype(np.float32)
    if method == "geomean":
        out = np.exp(sum(w * np.log(_clip_probs(p)) for w, p in zip(weights_arr, predictions)))
        return out.astype(np.float32)
    if method == "rank":
        return rank_average(predictions, weights_arr.tolist())
    if method == "logit":
        logits = sum(w * probs_to_logits(p) for w, p in zip(weights_arr, predictions))
        return logits_to_probs(logits).astype(np.float32)
    raise ValueError(f"Unknown ensemble method: {method}")

