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


class AttentionPool1d(nn.Module):
    """Soft-attention temporal pooling: learns which time frames are most relevant."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        hidden = max(1, in_channels // 4)
        self.attn = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        xt = x.permute(0, 2, 1)  # [B, T, C]
        w = torch.softmax(self.attn(xt), dim=1)  # [B, T, 1]
        return (xt * w).sum(dim=1)  # [B, C]


class PANNsCNN(nn.Module):
    """PANNs-style CNN classifier for log-mel spectrograms.

    pool_type options:
      'mean_max'  — concat of mean and max over time (default, CNN14-style)
      'attention' — learned soft-attention over time frames
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        channels: list[int] | tuple[int, ...] = (64, 128, 256, 512, 1024),
        dropout: float = 0.2,
        head_dropout: float = 0.4,
        pool_type: str = "mean_max",
    ) -> None:
        super().__init__()
        blocks = []
        prev = in_channels
        for ch in channels:
            blocks.append(ConvBlock(prev, ch, dropout=dropout))
            blocks.append(nn.AvgPool2d(kernel_size=2, stride=2))
            prev = ch
        self.features = nn.Sequential(*blocks)
        self.pool_type = pool_type.lower()
        if self.pool_type == "attention":
            self.temporal_pool: nn.Module = AttentionPool1d(prev)
            embed_in = prev
        else:
            self.temporal_pool = nn.Identity()
            embed_in = prev * 2
        self.embed = nn.Sequential(
            nn.Linear(embed_in, prev),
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
        x = x.mean(dim=2)  # avg over frequency → [B, C, T]
        if self.pool_type == "attention":
            x = self.temporal_pool(x)  # [B, C]
        else:
            x = torch.cat([torch.amax(x, dim=-1), x.mean(dim=-1)], dim=1)  # [B, 2C]
        return self.classifier(self.embed(x))


def build_panns(num_classes: int, cfg: dict) -> PANNsCNN:
    return PANNsCNN(
        num_classes=num_classes,
        in_channels=int(cfg.get("in_channels", 1)),
        channels=tuple(cfg.get("channels", [64, 128, 256, 512, 1024])),
        dropout=float(cfg.get("dropout", 0.2)),
        head_dropout=float(cfg.get("head_dropout", 0.4)),
        pool_type=str(cfg.get("pool_type", "mean_max")),
    )

