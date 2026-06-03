from __future__ import annotations

from pathlib import Path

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


def compute_species_priors(data_root: str | Path, class_cols: list[str]) -> np.ndarray:
    """Estimate per-class prior probability from training-data label frequency.

    Used to nudge model predictions toward the base rate of each species.
    A small alpha (0.05–0.1) can improve calibration for very rare classes.
    """
    import pandas as pd
    from src.data.metadata import parse_label_list

    data_root = Path(data_root)
    train_csv = data_root / "train.csv"
    if not train_csv.exists():
        train_csv = data_root / "train_metadata.csv"

    label_to_idx = {label: i for i, label in enumerate(class_cols)}
    counts = np.zeros(len(class_cols), dtype=np.float64)

    df = pd.read_csv(train_csv)
    for _, row in df.iterrows():
        primary = str(row.get("primary_label", ""))
        idx = label_to_idx.get(primary)
        if idx is not None:
            counts[idx] += 1.0
        for sec in parse_label_list(row.get("secondary_labels", [])):
            idx = label_to_idx.get(sec)
            if idx is not None:
                counts[idx] += 0.5  # weight secondaries lower

    total = counts.sum()
    if total == 0:
        return np.ones(len(class_cols), dtype=np.float32) / len(class_cols)
    return (counts / total).astype(np.float32)

