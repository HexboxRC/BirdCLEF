from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def fit_oof_calibration(oof_npz_files: list[str | Path]) -> list:
    """Fit per-class isotonic regression on concatenated OOF predictions.

    Each .npz file must contain 'preds' [N, C] and 'targets' [N, C] arrays,
    which train_loop.py writes to checkpoints/<exp>/oof_fold_<k>.npz.

    Returns a list of C calibrators (None for classes with no positives).
    """
    from sklearn.isotonic import IsotonicRegression

    all_preds, all_targets = [], []
    for path in oof_npz_files:
        data = np.load(path)
        all_preds.append(data["preds"])
        all_targets.append(data["targets"])

    if not all_preds:
        raise ValueError("No OOF .npz files found — run training first.")

    preds = np.concatenate(all_preds, axis=0).astype(np.float64)   # [N, C]
    targets = np.concatenate(all_targets, axis=0).astype(np.float64)

    calibrators: list = []
    for c in range(preds.shape[1]):
        y_true = targets[:, c]
        y_pred = preds[:, c]
        n_pos = y_true.sum()
        if n_pos == 0 or n_pos == len(y_true):
            calibrators.append(None)
        else:
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(y_pred, y_true)
            calibrators.append(ir)

    n_fit = sum(1 for c in calibrators if c is not None)
    print(f"[calibration] Fitted {n_fit}/{len(calibrators)} per-class isotonic calibrators.")
    return calibrators


def apply_calibration(preds: np.ndarray, calibrators: list) -> np.ndarray:
    """Apply per-class isotonic calibration. Skips classes with no calibrator."""
    out = preds.copy().astype(np.float64)
    for c, cal in enumerate(calibrators):
        if cal is not None:
            out[:, c] = cal.predict(preds[:, c].astype(np.float64))
    return out.astype(np.float32)


def save_calibration(calibrators: list, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(calibrators, f)
    print(f"[calibration] Saved to {path}")


def load_calibration(path: str | Path) -> list:
    with open(path, "rb") as f:
        return pickle.load(f)


def fit_and_save(ckpt_dir: str | Path, experiment_name: str, n_folds: int = 5) -> Path:
    """Convenience: find all oof_fold_*.npz in ckpt_dir, fit, and save calibration.pkl."""
    ckpt_dir = Path(ckpt_dir)
    exp_dir = ckpt_dir / experiment_name
    oof_files = sorted(exp_dir.glob("oof_fold_*.npz"))
    if not oof_files:
        raise FileNotFoundError(f"No oof_fold_*.npz files found in {exp_dir}")
    calibrators = fit_oof_calibration(oof_files)
    out_path = exp_dir / "calibration.pkl"
    save_calibration(calibrators, out_path)
    return out_path
