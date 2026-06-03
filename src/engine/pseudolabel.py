from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.config import get_cfg
from src.data.dataset import load_audio_mono
from src.data.transforms_audio import normalize_waveform
from src.engine.inference import ModelBundle, make_windows, predict_windows


def generate_pseudo_labels(
    bundle: ModelBundle,
    audio_paths: list[str | Path],
    cfg: dict,
    threshold: float = 0.5,
    top_k: int = 3,
) -> pd.DataFrame:
    """Run the model over unlabeled soundscape segments and keep high-confidence windows.

    Args:
        threshold: minimum predicted probability for a label to be kept
        top_k:     maximum number of labels per window

    Returns a DataFrame with columns matching the training metadata schema so it
    can be concat'd with df inside train_one_fold / train_cv.
    """
    sample_rate = int(bundle.audio_cfg.get("sample_rate", get_cfg(cfg, "audio.sample_rate", 32000)))
    window_sec = float(get_cfg(cfg, "infer.window_seconds", get_cfg(cfg, "audio.duration_seconds", 5.0)))
    hop_sec = float(get_cfg(cfg, "infer.hop_seconds", window_sec))
    batch_size = int(get_cfg(cfg, "infer.batch_size", 64))

    rows = []
    for path in tqdm(list(audio_paths), desc="pseudo-labeling"):
        path = Path(path)
        try:
            waveform = load_audio_mono(path, sample_rate)
            waveform = normalize_waveform(waveform)
            windows, starts, ends = make_windows(waveform, sample_rate, window_sec, hop_sec)
            preds = predict_windows(bundle, windows, batch_size=batch_size)
            for pred, start, end in zip(preds, starts, ends):
                top_idx = np.argsort(pred)[::-1][:top_k]
                labels = [bundle.labels[j] for j in top_idx if pred[j] >= threshold]
                if not labels:
                    continue
                rows.append({
                    "filename": path.name,
                    "source": "train_soundscapes",  # reuse soundscape loading path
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
    print(f"[pseudolabel] Generated {len(df)} pseudo-labeled windows from {len(list(audio_paths))} files "
          f"(threshold={threshold})")
    return df


def save_pseudo_labels(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"[pseudolabel] Saved to {path}")


def load_pseudo_labels(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
