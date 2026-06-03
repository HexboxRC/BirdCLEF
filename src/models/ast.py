from __future__ import annotations

import torch
from torch import nn


class SpecImageBackbone(nn.Module):
    """timm-backed spectrogram image classifier.

    Supports single-channel spectrograms with optional repeat_channels=True
    to replicate the mel into 3 channels for full pretrained weight transfer.
    Set image_size to null/None to skip resizing (recommended for audio — let
    the model's global pool handle arbitrary spectrogram shapes).
    """

    def __init__(self, num_classes: int, cfg: dict) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("Install timm to use model.name=ast or model.name=timm") from exc
        model_name = cfg.get("timm_model", "tf_efficientnetv2_s")
        pretrained = bool(cfg.get("pretrained", True))
        in_chans = int(cfg.get("in_channels", 1))
        self.repeat_channels = bool(cfg.get("repeat_channels", False)) and in_chans == 1
        backbone_in_chans = 3 if self.repeat_channels else in_chans

        img_size = cfg.get("image_size")
        if img_size is not None:
            self.resize: nn.Module = nn.Upsample(
                size=tuple(img_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            self.resize = nn.Identity()

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=backbone_in_chans,
            num_classes=num_classes,
            drop_rate=float(cfg.get("dropout", 0.0)),
            global_pool="avg",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resize(x)
        if self.repeat_channels:
            x = x.repeat(1, 3, 1, 1)
        return self.backbone(x)

