from __future__ import annotations

import torch
from torch import nn


class EfficientATWrapper(nn.Module):
    """Wraps CPJKU EfficientAT (AudioSet pretrained) for BirdCLEF classification.

    Pretrained models available: mn10_as, mn20_as, mn30_as, mn40_as
    (mn = MobileNet-style, _as = AudioSet pretrained)

    Install: pip install git+https://github.com/fschmid56/EfficientAT.git
    Or attach the EfficientAT Kaggle dataset and add to sys.path.

    mn10_as is the sweet spot: strong AudioSet features, fast CPU inference.
    mn20_as is better but ~2x slower.
    """

    def __init__(self, num_classes: int, model_name: str = "mn10_as", head_dropout: float = 0.3) -> None:
        super().__init__()
        try:
            from hear21passt.base import load_model as _load  # noqa: F401
        except ImportError:
            pass
        try:
            import torch.hub
            self.backbone = torch.hub.load(
                "fschmid56/EfficientAT",
                model_name,
                pretrained=True,
                map_location="cpu",
            )
        except Exception as exc:
            raise ImportError(
                f"Could not load EfficientAT model '{model_name}'. "
                "Install with:\n"
                "  pip install git+https://github.com/fschmid56/EfficientAT.git\n"
                "Then re-run. Alternatively use model.name=ast with "
                "timm_model=convnextv2_tiny.fcmae_ft_in22k_in1k as a strong fallback."
            ) from exc

        # Replace the original AudioSet head with our species head
        in_features = self._get_feature_dim()
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(in_features, num_classes),
        )

    def _get_feature_dim(self) -> int:
        # probe the backbone to get its embedding size
        self.backbone.classifier = nn.Identity()
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 128, 500)
            try:
                out = self.backbone(dummy)
                return out.shape[-1]
            except Exception:
                return 960  # mn10_as default

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_efficientat(num_classes: int, cfg: dict) -> EfficientATWrapper:
    return EfficientATWrapper(
        num_classes=num_classes,
        model_name=str(cfg.get("efficientat_model", "mn10_as")),
        head_dropout=float(cfg.get("head_dropout", 0.3)),
    )
