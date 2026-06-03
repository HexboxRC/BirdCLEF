from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_cfg
from src.engine.calibration import apply_calibration, load_calibration
from src.engine.ensemble import ensemble_predictions
from src.engine.inference import infer_soundscape, load_model_bundle, sample_row_segments
from src.engine.postprocess import blend_with_priors, compute_species_priors, temporal_smooth
from src.utils import ensure_dir, get_device


def _test_files(data_root: Path) -> list[Path]:
    test_dir = data_root / "test_soundscapes"
    return sorted(test_dir.glob("*.ogg")) if test_dir.exists() else []


def create_submission(cfg: dict, checkpoint_paths: list[str] | None = None, output_path: str | Path | None = None) -> Path:
    data_root = Path(get_cfg(cfg, "paths.data_root", "/kaggle/input/birdclef-2026"))
    sample_path = data_root / "sample_submission.csv"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sample submission: {sample_path}")
    sample = pd.read_csv(sample_path)
    class_cols = [c for c in sample.columns if c != "row_id"]
    checkpoint_paths = checkpoint_paths or list(get_cfg(cfg, "infer.checkpoint_paths", []))
    if not checkpoint_paths:
        raise ValueError("No checkpoints provided. Set infer.checkpoint_paths or pass --checkpoint.")

    device = get_device(str(get_cfg(cfg, "infer.device", "auto")))
    bundles = [load_model_bundle(cfg, path, device) for path in checkpoint_paths]
    for bundle in bundles:
        if bundle.labels != class_cols:
            missing = set(class_cols).symmetric_difference(bundle.labels)
            raise ValueError(f"Checkpoint labels do not match sample submission. Difference size={len(missing)}")

    row_segments = sample_row_segments(sample)
    files = _test_files(data_root)
    if not files:
        output_path = Path(output_path or get_cfg(cfg, "infer.output_path", "submission.csv"))
        sample.to_csv(output_path, index=False)
        return output_path

    pred_by_row: dict[str, np.ndarray] = {}
    weights = get_cfg(cfg, "ensemble.weights")
    method = str(get_cfg(cfg, "ensemble.method", "logit"))
    smooth_kernel = int(get_cfg(cfg, "postprocess.smoothing_kernel", 1))

    for audio_path in files:
        stem = audio_path.stem
        segment_ends = row_segments.get(stem)
        per_model = []
        for bundle in bundles:
            ends, preds = infer_soundscape(bundle, audio_path, cfg, segment_ends=segment_ends)
            preds = temporal_smooth(preds, smooth_kernel)
            per_model.append(preds)
        final = ensemble_predictions(per_model, weights=weights, method=method)
        for end, pred in zip(ends, final):
            pred_by_row[f"{stem}_{int(end)}"] = pred

    out = sample.copy()
    values = np.zeros((len(out), len(class_cols)), dtype=np.float32)
    for i, row_id in enumerate(out["row_id"].astype(str)):
        if row_id in pred_by_row:
            values[i] = pred_by_row[row_id]

    # Optional: isotonic calibration from OOF predictions
    cal_path = get_cfg(cfg, "postprocess.calibration_path")
    if cal_path and Path(cal_path).exists():
        calibrators = load_calibration(cal_path)
        values = apply_calibration(values, calibrators)
        print(f"Applied OOF calibration from {cal_path}")

    # Optional: species prior blending (nudge toward training frequency)
    prior_alpha = float(get_cfg(cfg, "postprocess.prior_alpha", 0.0))
    if prior_alpha > 0:
        data_root = Path(get_cfg(cfg, "paths.data_root", "/kaggle/input/birdclef-2026"))
        priors = compute_species_priors(data_root, class_cols)
        values = blend_with_priors(values, priors, alpha=prior_alpha)
        print(f"Blended species priors (alpha={prior_alpha})")

    out[class_cols] = values
    output_path = Path(output_path or get_cfg(cfg, "infer.output_path", "submission.csv"))
    ensure_dir(output_path.parent)
    out.to_csv(output_path, index=False)
    return output_path

