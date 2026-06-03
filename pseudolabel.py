"""Pseudo-label unlabeled soundscapes and (optionally) fit OOF calibration.

Typical usage after training all 5 folds:

  # 1. Generate pseudo-labels from train_soundscapes using best checkpoint(s)
  python pseudolabel.py \\
      --config configs/efficientnet_b3.yaml \\
      --checkpoint checkpoints/convnextv2_tiny/fold_0.pt \\
      --checkpoint checkpoints/convnextv2_tiny/fold_1.pt \\
      --soundscape-dir data/birdclef-2026/train_soundscapes \\
      --output outputs/pseudo_labels.parquet \\
      --threshold 0.5

  # 2. Fit isotonic calibration from OOF preds saved during training
  python pseudolabel.py \\
      --config configs/efficientnet_b3.yaml \\
      --fit-calibration \\
      --ckpt-dir checkpoints/convnextv2_tiny \\
      --output checkpoints/convnextv2_tiny/calibration.pkl

  # 3. Retrain with pseudo-labels appended to training data
  python train.py --config configs/efficientnet_b3.yaml \\
      --override paths.data_root=data/birdclef-2026 \\
      --override paths.pseudo_labels=outputs/pseudo_labels.parquet \\
      --override experiment_name=convnextv2_tiny_pl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config, merge_overrides
from src.engine.inference import load_model_bundle
from src.engine.pseudolabel import generate_pseudo_labels, save_pseudo_labels
from src.utils import get_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", action="append", dest="checkpoints", default=[])
    p.add_argument("--soundscape-dir", default=None, help="Directory of .ogg soundscapes to pseudo-label")
    p.add_argument("--output", default="outputs/pseudo_labels.parquet")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--fit-calibration", action="store_true",
                   help="Fit isotonic calibration from OOF .npz files instead of pseudo-labeling")
    p.add_argument("--ckpt-dir", default=None, help="Checkpoint dir for --fit-calibration")
    p.add_argument("--override", action="append", default=[])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = merge_overrides(load_config(args.config), args.override)

    if args.fit_calibration:
        from src.engine.calibration import fit_and_save
        ckpt_dir = Path(args.ckpt_dir or cfg.get("paths", {}).get("checkpoint_dir", "checkpoints"))
        exp = cfg.get("experiment_name", "exp")
        out = fit_and_save(ckpt_dir, exp)
        print(f"Calibration saved to {out}")
        return

    if not args.checkpoints:
        raise SystemExit("Provide at least one --checkpoint for pseudo-labeling.")
    if not args.soundscape_dir:
        raise SystemExit("Provide --soundscape-dir (path to .ogg soundscapes).")

    soundscape_dir = Path(args.soundscape_dir)
    audio_paths = sorted(soundscape_dir.glob("*.ogg")) + sorted(soundscape_dir.glob("*.wav"))
    if not audio_paths:
        raise SystemExit(f"No audio files found in {soundscape_dir}")

    device = get_device(str(cfg.get("infer", {}).get("device", "auto")))
    # Ensemble predictions from all provided checkpoints
    from src.engine.inference import make_windows, predict_windows
    from src.data.dataset import load_audio_mono
    from src.data.transforms_audio import normalize_waveform
    from src.engine.ensemble import ensemble_predictions
    import numpy as np

    bundles = [load_model_bundle(cfg, p, device) for p in args.checkpoints]

    # Use first bundle to drive the loop; average predictions across checkpoints
    sample_rate = int(bundles[0].audio_cfg.get("sample_rate", 32000))
    window_sec = float(cfg.get("infer", {}).get("window_seconds", 5.0))
    hop_sec = float(cfg.get("infer", {}).get("hop_seconds", window_sec))
    batch_size = int(cfg.get("infer", {}).get("batch_size", 64))
    threshold = args.threshold

    import pandas as pd
    from tqdm.auto import tqdm

    rows = []
    for path in tqdm(audio_paths, desc="pseudo-labeling"):
        try:
            waveform = load_audio_mono(path, sample_rate)
            waveform = normalize_waveform(waveform)
            windows, starts, ends = make_windows(waveform, sample_rate, window_sec, hop_sec)
            per_ckpt = [predict_windows(b, windows, batch_size=batch_size) for b in bundles]
            preds = ensemble_predictions(per_ckpt, method="logit") if len(per_ckpt) > 1 else per_ckpt[0]
            for pred, start, end in zip(preds, starts, ends):
                top_idx = np.argsort(pred)[::-1][:args.top_k]
                labels = [bundles[0].labels[j] for j in top_idx if pred[j] >= threshold]
                if not labels:
                    continue
                rows.append({
                    "filename": path.name,
                    "source": "train_soundscapes",
                    "start": float(start),
                    "end": float(end),
                    "primary_label": labels[0],
                    "secondary_labels": str(labels[1:]),
                    "labels": labels,
                    "row_index": -1,
                    "fold": -1,
                })
        except Exception:
            continue

    df = pd.DataFrame(rows)
    print(f"Generated {len(df)} pseudo-labeled windows from {len(audio_paths)} files.")
    save_pseudo_labels(df, args.output)


if __name__ == "__main__":
    main()
