from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.config import get_cfg
from src.data.dataset import crop_or_pad, load_audio_mono
from src.data.metadata import load_class_labels
from src.data.transforms_audio import LogMelExtractor, cfg_from_dict, normalize_waveform
from src.models.factory import create_model
from src.utils import get_device


@dataclass
class ModelBundle:
    model: nn.Module
    labels: list[str]
    audio_cfg: dict[str, Any]
    device: torch.device


class WindowDataset(Dataset):
    def __init__(self, windows: torch.Tensor, audio_cfg: dict[str, Any]) -> None:
        self.windows = windows
        self.mel = LogMelExtractor(cfg_from_dict(audio_cfg))

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.mel(self.windows[idx]).float()


def load_model_bundle(cfg: dict, checkpoint_path: str | Path, device: torch.device | None = None) -> ModelBundle:
    checkpoint_path = Path(checkpoint_path)
    device = device or get_device(str(get_cfg(cfg, "infer.device", "auto")))
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_cfg = ckpt.get("cfg", cfg) if isinstance(ckpt, dict) else cfg
    labels = ckpt.get("labels") if isinstance(ckpt, dict) and "labels" in ckpt else load_class_labels(get_cfg(cfg, "paths.data_root"))
    model = create_model(len(labels), ckpt_cfg).to(device)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    model.eval()
    return ModelBundle(model=model, labels=list(labels), audio_cfg=ckpt_cfg.get("audio", cfg.get("audio", {})), device=device)


def make_windows(
    waveform: torch.Tensor,
    sample_rate: int,
    window_seconds: float,
    hop_seconds: float,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    window = int(sample_rate * window_seconds)
    hop = int(sample_rate * hop_seconds)
    if waveform.numel() <= window:
        return crop_or_pad(waveform, window, random_crop=False).unsqueeze(0), np.array([0.0]), np.array([window_seconds])
    starts = list(range(0, max(1, waveform.numel() - window + 1), hop))
    last = waveform.numel() - window
    if starts[-1] != last:
        starts.append(last)
    windows = torch.stack([waveform[s : s + window] for s in starts])
    starts_s = np.asarray(starts, dtype=np.float32) / sample_rate
    ends_s = starts_s + window_seconds
    return windows, starts_s, ends_s


@torch.no_grad()
def _predict_windows_inner(
    bundle: ModelBundle,
    windows: torch.Tensor,
    batch_size: int = 64,
    num_workers: int = 0,
) -> np.ndarray:
    ds = WindowDataset(windows, bundle.audio_cfg)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    preds = []
    for x in tqdm(loader, desc="infer windows", leave=False):
        x = x.to(bundle.device, non_blocking=True)
        logits = bundle.model(x)
        preds.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def predict_windows(
    bundle: ModelBundle,
    windows: torch.Tensor,
    batch_size: int = 64,
    num_workers: int = 0,
    tta: bool = False,
) -> np.ndarray:
    preds = _predict_windows_inner(bundle, windows, batch_size, num_workers)
    if tta:
        # Time-flip TTA: reversing the time axis is a free, label-preserving augmentation
        preds_flip = _predict_windows_inner(bundle, windows.flip(-1), batch_size, num_workers)
        preds = (preds + preds_flip) * 0.5
    return preds


def aggregate_to_segments(
    window_preds: np.ndarray,
    window_starts: np.ndarray,
    window_ends: np.ndarray,
    segment_ends: list[int],
    segment_seconds: float = 5.0,
    method: str = "mean",
) -> np.ndarray:
    out = []
    for end in segment_ends:
        seg_start = float(end) - segment_seconds
        seg_end = float(end)
        overlap = (window_starts < seg_end) & (window_ends > seg_start)
        if not overlap.any():
            centers = (window_starts + window_ends) / 2
            overlap[np.argmin(np.abs(centers - (seg_start + seg_end) / 2))] = True
        selected = window_preds[overlap]
        if method == "max":
            out.append(selected.max(axis=0))
        elif method == "mean_max":
            out.append(0.5 * selected.mean(axis=0) + 0.5 * selected.max(axis=0))
        else:
            out.append(selected.mean(axis=0))
    return np.stack(out).astype(np.float32)


def infer_soundscape(
    bundle: ModelBundle,
    audio_path: str | Path,
    cfg: dict,
    segment_ends: list[int] | None = None,
) -> tuple[list[int], np.ndarray]:
    sample_rate = int(bundle.audio_cfg.get("sample_rate", get_cfg(cfg, "audio.sample_rate", 32000)))
    waveform = load_audio_mono(audio_path, sample_rate)
    waveform = normalize_waveform(waveform)
    window_seconds = float(get_cfg(cfg, "infer.window_seconds", get_cfg(cfg, "audio.duration_seconds", 5.0)))
    hop_seconds = float(get_cfg(cfg, "infer.hop_seconds", window_seconds))
    windows, starts, ends = make_windows(waveform, sample_rate, window_seconds, hop_seconds)
    preds = predict_windows(
        bundle,
        windows,
        batch_size=int(get_cfg(cfg, "infer.batch_size", 64)),
        num_workers=int(get_cfg(cfg, "infer.num_workers", 0)),
        tta=bool(get_cfg(cfg, "infer.tta", False)),
    )
    if segment_ends is None:
        clip_seconds = waveform.numel() / sample_rate
        segment_seconds = float(get_cfg(cfg, "infer.segment_seconds", 5.0))
        segment_ends = list(range(int(segment_seconds), int(np.ceil(clip_seconds)) + 1, int(segment_seconds)))
    segment_preds = aggregate_to_segments(
        preds,
        starts,
        ends,
        segment_ends,
        float(get_cfg(cfg, "infer.segment_seconds", 5.0)),
        str(get_cfg(cfg, "infer.aggregation", "mean")),
    )
    return segment_ends, segment_preds


def sample_row_segments(sample_submission: pd.DataFrame) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for row_id in sample_submission["row_id"].astype(str):
        stem, end = row_id.rsplit("_", 1)
        mapping.setdefault(stem, []).append(int(end))
    return {k: sorted(v) for k, v in mapping.items()}

