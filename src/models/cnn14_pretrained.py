from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class PANNsConvBlock(nn.Module):
    """ConvBlock with key names that match the PANNs checkpoint exactly."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_size[0] > 1 or pool_size[1] > 1:
            x = F.avg_pool2d(x, kernel_size=pool_size)
        return x


class CNN14(nn.Module):
    """CNN14 architecture whose weight keys match the PANNs AudioSet checkpoint.

    Pretrained weights (AudioSet, 32 kHz):
      https://zenodo.org/record/3987831  →  Cnn14_mAP=0.431.pth

    Place the .pth file anywhere accessible and set model.panns_ckpt in your config.
    On Kaggle, upload the .pth as a dataset and point panns_ckpt to its path.

    The model transposes the spectrogram from [B,1,F,T] → [B,1,T,F] internally
    to match the convention used during PANNs pretraining.
    """

    def __init__(self, num_classes: int, head_dropout: float = 0.3) -> None:
        super().__init__()
        self.conv_block1 = PANNsConvBlock(1, 64)
        self.conv_block2 = PANNsConvBlock(64, 128)
        self.conv_block3 = PANNsConvBlock(128, 256)
        self.conv_block4 = PANNsConvBlock(256, 512)
        self.conv_block5 = PANNsConvBlock(512, 1024)
        self.conv_block6 = PANNsConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.head_dropout = head_dropout
        self.classifier = nn.Linear(2048, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def load_panns_weights(self, checkpoint_path: str | Path) -> tuple[int, list[str]]:
        """Load matching layers from a PANNs checkpoint; skip head and shape mismatches."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        own = self.state_dict()
        to_load = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in to_load and "classifier" not in k]
        self.load_state_dict(to_load, strict=False)
        return len(to_load), missing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Transpose [B,1,F,T] → [B,1,T,F] to match PANNs training convention
        x = x.transpose(2, 3)
        x = F.dropout(self.conv_block1(x, (2, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block2(x, (2, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block3(x, (2, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block4(x, (2, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block5(x, (2, 2)), p=0.2, training=self.training)
        x = F.dropout(self.conv_block6(x, (1, 1)), p=0.2, training=self.training)
        x = x.mean(dim=3)                                        # avg over freq → [B, 2048, T']
        x = torch.amax(x, dim=-1) + x.mean(dim=-1)              # PANNs uses sum(max, mean) over T
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        x = F.dropout(x, p=self.head_dropout, training=self.training)
        return self.classifier(x)


def build_cnn14(num_classes: int, cfg: dict) -> CNN14:
    model = CNN14(
        num_classes=num_classes,
        head_dropout=float(cfg.get("head_dropout", 0.3)),
    )
    panns_ckpt = cfg.get("panns_ckpt")
    if panns_ckpt and Path(panns_ckpt).exists():
        loaded, missing = model.load_panns_weights(panns_ckpt)
        print(f"[CNN14] Loaded {loaded} pretrained layers from {panns_ckpt}")
        if missing:
            print(f"[CNN14] Not loaded (random init): {missing[:5]}")
    elif panns_ckpt:
        print(f"[CNN14] panns_ckpt not found at '{panns_ckpt}' — training from scratch.")
    return model
