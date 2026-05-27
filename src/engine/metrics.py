from __future__ import annotations

import numpy as np


def _valid_binary_classes(y_true: np.ndarray) -> np.ndarray:
    positives = y_true.sum(axis=0)
    negatives = y_true.shape[0] - positives
    return (positives > 0) & (negatives > 0)


def macro_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Macro ROC-AUC, skipping classes with only one target value.

    Public competition references indicate BirdCLEF+ 2026 uses macro ROC-AUC
    with classes lacking positives skipped. Skipping no-positive/no-negative
    classes locally avoids undefined sklearn behavior on small folds.
    """
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    valid = _valid_binary_classes(y_true)
    if not valid.any():
        return float("nan")
    return float(roc_auc_score(y_true[:, valid], y_score[:, valid], average="macro"))


def mean_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    valid = y_true.sum(axis=0) > 0
    if not valid.any():
        return float("nan")
    return float(average_precision_score(y_true[:, valid], y_score[:, valid], average="macro"))


def per_class_auc(y_true: np.ndarray, y_score: np.ndarray, labels: list[str]) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    scores: dict[str, float] = {}
    valid = _valid_binary_classes(y_true)
    for idx, label in enumerate(labels):
        if not valid[idx]:
            scores[label] = float("nan")
            continue
        scores[label] = float(roc_auc_score(y_true[:, idx], y_score[:, idx]))
    return scores


def per_class_average_precision(
    y_true: np.ndarray, y_score: np.ndarray, labels: list[str]
) -> dict[str, float]:
    from sklearn.metrics import average_precision_score

    scores: dict[str, float] = {}
    for idx, label in enumerate(labels):
        if y_true[:, idx].sum() == 0:
            scores[label] = float("nan")
            continue
        scores[label] = float(average_precision_score(y_true[:, idx], y_score[:, idx]))
    return scores


def multilabel_confusion_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    labels: list[str],
    threshold: float = 0.5,
) -> dict[str, dict[str, int]]:
    pred = y_score >= threshold
    true = y_true.astype(bool)
    out: dict[str, dict[str, int]] = {}
    for idx, label in enumerate(labels):
        tp = int((pred[:, idx] & true[:, idx]).sum())
        fp = int((pred[:, idx] & ~true[:, idx]).sum())
        fn = int((~pred[:, idx] & true[:, idx]).sum())
        tn = int((~pred[:, idx] & ~true[:, idx]).sum())
        out[label] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    return out

