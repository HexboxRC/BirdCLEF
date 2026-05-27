from __future__ import annotations

import torch
from torch import nn


class SpecImageBackbone(nn.Module):
    """Optional timm-backed spectrogram image classifier.

    This gives the project a transformer/ConvNeXt-compatible interface without
    making timm a hard runtime path for the baseline PANNs model.
    """

    def __init__(self, num_classes: int, cfg: dict) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("Install timm to use model.name=ast or model.name=timm") from exc
        model_name = cfg.get("timm_model", "vit_base_patch16_224")
        pretrained = bool(cfg.get("pretrained", True))
        in_chans = int(cfg.get("in_channels", 1))
        self.resize = nn.Upsample(
            size=tuple(cfg.get("image_size", [224, 224])),
            mode="bilinear",
            align_corners=False,
        )
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=num_classes,
            drop_rate=float(cfg.get("dropout", 0.0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.resize(x))

