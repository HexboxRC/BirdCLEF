from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import get_cfg, save_config
from src.data.dataset import BirdCLEFDataset, make_rare_sampler
from src.data.metadata import add_folds, labels_to_multihot, load_class_labels, load_training_metadata
from src.engine.metrics import macro_roc_auc, mean_average_precision
from src.models.factory import create_model
from src.utils import ensure_dir, get_device, seed_everything, write_jsonl


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        loss = bce * (1 - pt).pow(self.gamma)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "x": torch.stack([b["x"] for b in batch]),
        "y": torch.stack([b["y"] for b in batch]),
        "filename": [b["filename"] for b in batch],
    }


def _mixup(x: torch.Tensor, y: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0 or x.size(0) < 2:
        return x, y
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(x.size(0), device=x.device)
    return x * lam + x[perm] * (1 - lam), y * lam + y[perm] * (1 - lam)


def _cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """CutMix: paste a random spectrogram crop from a shuffled sample, mix labels by area."""
    if alpha <= 0 or x.size(0) < 2:
        return x, y
    lam = np.random.beta(alpha, alpha)
    _, _, H, W = x.shape
    cut_ratio = (1.0 - lam) ** 0.5
    cut_h = max(1, int(H * cut_ratio))
    cut_w = max(1, int(W * cut_ratio))
    cy = np.random.randint(0, H)
    cx = np.random.randint(0, W)
    y1, y2 = max(0, cy - cut_h // 2), min(H, cy - cut_h // 2 + cut_h)
    x1, x2 = max(0, cx - cut_w // 2), min(W, cx - cut_w // 2 + cut_w)
    perm = torch.randperm(x.size(0), device=x.device)
    out = x.clone()
    out[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    lam = 1.0 - float((y2 - y1) * (x2 - x1)) / float(H * W)
    return out, y * lam + y[perm] * (1 - lam)


def _targets_for_df(df: pd.DataFrame, labels: list[str]) -> np.ndarray:
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    return np.stack([labels_to_multihot(labs, label_to_idx) for labs in df["labels"]])


def _build_loss(cfg: dict, train_df: pd.DataFrame, labels: list[str], device: torch.device) -> nn.Module:
    pos_weight = None
    if bool(get_cfg(cfg, "train.class_weights", True)):
        y = _targets_for_df(train_df, labels)
        pos = y.sum(axis=0)
        neg = y.shape[0] - pos
        weight = np.clip(neg / np.maximum(pos, 1.0), 1.0, float(get_cfg(cfg, "train.max_pos_weight", 20.0)))
        pos_weight = torch.tensor(weight, dtype=torch.float32, device=device)
    loss_name = str(get_cfg(cfg, "train.loss", "bce")).lower()
    if loss_name == "focal":
        return FocalLoss(float(get_cfg(cfg, "train.focal_gamma", 2.0)), pos_weight=pos_weight)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def _build_scheduler(cfg: dict, optimizer: torch.optim.Optimizer, steps_per_epoch: int):
    scheduler_name = str(get_cfg(cfg, "train.scheduler", "cosine")).lower()
    epochs = int(get_cfg(cfg, "train.epochs", 10))
    warmup_epochs = int(get_cfg(cfg, "train.warmup_epochs", 0))
    total_steps = max(1, epochs * max(1, steps_per_epoch))
    warmup_steps = max(0, warmup_epochs * max(1, steps_per_epoch))
    if scheduler_name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(get_cfg(cfg, "train.lr", 1e-3)),
            epochs=epochs,
            steps_per_epoch=max(1, steps_per_epoch),
        )
    if scheduler_name == "cosine":
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps - warmup_steps)
        )
        if warmup_steps > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
            )
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
            )
        return cosine
    return None


def train_one_fold(cfg: dict, fold: int) -> dict[str, Any]:
    seed_everything(int(get_cfg(cfg, "train.seed", 42)) + fold, bool(get_cfg(cfg, "train.deterministic", False)))
    data_root = Path(get_cfg(cfg, "paths.data_root", "/kaggle/input/birdclef-2026"))
    labels = load_class_labels(data_root)
    df = load_training_metadata(data_root, bool(get_cfg(cfg, "dataset.use_soundscape_labels", True)))
    folds_path = get_cfg(cfg, "paths.folds_csv")
    if folds_path and Path(folds_path).exists():
        folded = pd.read_csv(folds_path)
        df = df.merge(folded[["row_index", "fold"]], on="row_index", how="left")
    elif "fold" not in df.columns:
        df = add_folds(
            df,
            int(get_cfg(cfg, "cv.n_splits", 5)),
            int(get_cfg(cfg, "train.seed", 42)),
            str(get_cfg(cfg, "cv.strategy", "stratified")),
            get_cfg(cfg, "cv.group_col"),
        )

    max_train = get_cfg(cfg, "train.max_train_samples")
    max_val = get_cfg(cfg, "train.max_val_samples")
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)

    pseudo_path = get_cfg(cfg, "paths.pseudo_labels")
    if pseudo_path and Path(pseudo_path).exists():
        pseudo_df = pd.read_parquet(pseudo_path)
        pseudo_df["fold"] = -1  # never used for validation
        train_df = pd.concat([train_df, pseudo_df], ignore_index=True, sort=False)
        print(f"[pseudolabel] Appended {len(pseudo_df)} pseudo-labeled rows to training set.")
    if max_train:
        train_df = train_df.sample(min(len(train_df), int(max_train)), random_state=int(get_cfg(cfg, "train.seed", 42)))
    if max_val:
        val_df = val_df.sample(min(len(val_df), int(max_val)), random_state=int(get_cfg(cfg, "train.seed", 42)))
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError(f"Fold {fold} has train={len(train_df)} val={len(val_df)} rows")

    device = get_device(str(get_cfg(cfg, "train.device", "auto")))
    audio_cfg = cfg.get("audio", {})
    train_ds = BirdCLEFDataset(train_df, data_root, labels, audio_cfg, train=True)
    val_ds = BirdCLEFDataset(val_df, data_root, labels, audio_cfg, train=False)
    sampler = None
    shuffle = True
    if bool(get_cfg(cfg, "train.oversample_rare", False)):
        sampler = make_rare_sampler(train_df, labels, float(get_cfg(cfg, "train.oversample_power", 0.5)))
        shuffle = False
    train_loader = DataLoader(
        train_ds,
        batch_size=int(get_cfg(cfg, "train.batch_size", 32)),
        shuffle=shuffle,
        sampler=sampler,
        num_workers=int(get_cfg(cfg, "train.num_workers", 2)),
        pin_memory=device.type == "cuda",
        collate_fn=_collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(get_cfg(cfg, "train.val_batch_size", get_cfg(cfg, "train.batch_size", 32))),
        shuffle=False,
        num_workers=int(get_cfg(cfg, "train.num_workers", 2)),
        pin_memory=device.type == "cuda",
        collate_fn=_collate,
    )

    model = create_model(len(labels), cfg).to(device)
    criterion = _build_loss(cfg, train_df, labels, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(get_cfg(cfg, "train.lr", 1e-3)),
        weight_decay=float(get_cfg(cfg, "train.weight_decay", 1e-4)),
    )
    scheduler = _build_scheduler(cfg, optimizer, len(train_loader))
    amp = bool(get_cfg(cfg, "train.amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    mixup_alpha = float(get_cfg(cfg, "train.mixup_alpha", 0.0))
    cutmix_alpha = float(get_cfg(cfg, "train.cutmix_alpha", 0.0))
    grad_clip = float(get_cfg(cfg, "train.grad_clip", 0.0))

    out_dir = ensure_dir(Path(get_cfg(cfg, "paths.output_dir", "outputs")) / str(get_cfg(cfg, "experiment_name", "exp")))
    ckpt_dir = ensure_dir(Path(get_cfg(cfg, "paths.checkpoint_dir", "checkpoints")) / str(get_cfg(cfg, "experiment_name", "exp")))
    save_config(cfg, out_dir / "config.yaml")
    log_path = out_dir / "train_log.jsonl"
    best_metric = -np.inf
    best_path = ckpt_dir / f"fold_{fold}.pt"
    epochs = int(get_cfg(cfg, "train.epochs", 10))

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"fold {fold} epoch {epoch + 1}/{epochs}", leave=False)
        for batch in pbar:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            # Apply exactly one of mixup / cutmix per batch (randomly chosen when both enabled)
            if mixup_alpha > 0 and cutmix_alpha > 0:
                if np.random.rand() < 0.5:
                    x, y = _mixup(x, y, mixup_alpha)
                else:
                    x, y = _cutmix(x, y, cutmix_alpha)
            elif cutmix_alpha > 0:
                x, y = _cutmix(x, y, cutmix_alpha)
            else:
                x, y = _mixup(x, y, mixup_alpha)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            train_losses.append(float(loss.detach().cpu()))
            pbar.set_postfix(loss=np.mean(train_losses[-20:]))

        val_loss, auc, map_score, y_true, y_score = evaluate(
            model, val_loader, criterion, device, amp, return_arrays=True
        )
        row = {
            "fold": fold,
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "macro_auc": auc,
            "map": map_score,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - start_time, 2),
        }
        write_jsonl(log_path, row)
        print(row)
        metric = auc if not np.isnan(auc) else -np.inf
        if metric > best_metric:
            best_metric = metric
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "labels": labels,
                    "fold": fold,
                    "epoch": epoch + 1,
                    "macro_auc": auc,
                    "map": map_score,
                },
                best_path,
            )
            # Save OOF predictions for calibration fitting
            np.savez(ckpt_dir / f"oof_fold_{fold}.npz", preds=y_score, targets=y_true)

    return {"fold": fold, "best_metric": best_metric, "checkpoint": str(best_path)}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
    return_arrays: bool = False,
) -> tuple[float, float, float] | tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    preds = []
    targets = []
    for batch in tqdm(loader, desc="valid", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        losses.append(float(loss.detach().cpu()))
        preds.append(torch.sigmoid(logits).detach().cpu().numpy())
        targets.append(y.detach().cpu().numpy())
    y_true = np.concatenate(targets, axis=0)
    y_score = np.concatenate(preds, axis=0)
    metrics = float(np.mean(losses)), macro_roc_auc(y_true, y_score), mean_average_precision(y_true, y_score)
    if return_arrays:
        return *metrics, y_true, y_score
    return metrics
