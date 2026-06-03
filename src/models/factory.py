from __future__ import annotations

import torch
from torch import nn

from src.models.ast import SpecImageBackbone
from src.models.cnn14_pretrained import build_cnn14
from src.models.efficientat import build_efficientat
from src.models.panns import build_panns


def create_model(num_classes: int, cfg: dict) -> nn.Module:
    model_cfg = cfg.get("model", cfg)
    name = str(model_cfg.get("name", "panns")).lower()
    if name in {"panns", "panns_cnn"}:
        return build_panns(num_classes, model_cfg)
    if name in {"cnn14", "cnn14_pretrained"}:
        return build_cnn14(num_classes, model_cfg)
    if name in {"ast", "timm", "vit", "convnext"}:
        return SpecImageBackbone(num_classes, model_cfg)
    if name == "efficientat":
        return build_efficientat(num_classes, model_cfg)
    raise ValueError(f"Unknown model.name: {name}")


def load_checkpoint(model: nn.Module, checkpoint_path: str, map_location: str | torch.device = "cpu") -> dict:
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    cleaned = {}
    for key, value in state.items():
        cleaned[key.removeprefix("module.")] = value
    model.load_state_dict(cleaned, strict=True)
    return ckpt if isinstance(ckpt, dict) else {"model": state}

