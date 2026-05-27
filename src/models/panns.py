from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PANNsCNN(nn.Module):
    """PANNs-style CNN classifier for log-mel spectrograms.

    This is a clean reimplementation of the CNN14 idea: repeated 2D conv blocks,
    frequency/time pooling, and combined mean/max temporal pooling before the head.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        channels: list[int] | tuple[int, ...] = (64, 128, 256, 512, 1024),
        dropout: float = 0.2,
        head_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        blocks = []
        prev = in_channels
        for ch in channels:
            blocks.append(ConvBlock(prev, ch, dropout=dropout))
            blocks.append(nn.AvgPool2d(kernel_size=2, stride=2))
            prev = ch
        self.features = nn.Sequential(*blocks)
        self.embed = nn.Sequential(
            nn.Linear(prev * 2, prev),
            nn.LayerNorm(prev),
            nn.ReLU(inplace=True),
            nn.Dropout(head_dropout),
        )
        self.classifier = nn.Linear(prev, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.mean(dim=2)
        max_pool = torch.amax(x, dim=-1)
        mean_pool = torch.mean(x, dim=-1)
        x = torch.cat([max_pool, mean_pool], dim=1)
        x = self.embed(x)
        return self.classifier(x)


def build_panns(num_classes: int, cfg: dict) -> PANNsCNN:
    return PANNsCNN(
        num_classes=num_classes,
        in_channels=int(cfg.get("in_channels", 1)),
        channels=tuple(cfg.get("channels", [64, 128, 256, 512, 1024])),
        dropout=float(cfg.get("dropout", 0.2)),
        head_dropout=float(cfg.get("head_dropout", 0.4)),
    )

