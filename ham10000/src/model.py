"""
Configurable transfer-learning classifier for 7-class skin lesion classification.

Supported backbones
-------------------
  resnet18        (11.7M params)
  resnet50        (25.6M params)
  efficientnet_b3 (12.2M params, input 224×224 fine)
  efficientnet_b4 (19.3M params, input 224×224 fine)

The final classification head is replaced with a custom head for NUM_CLASSES outputs.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    EfficientNet_B3_Weights,
    EfficientNet_B4_Weights,
)

NUM_CLASSES = 7

# ---------------------------------------------------------------------------
# Architecture registry
# Each entry stores: constructor, pretrained weights enum, and head type.
# head_type="fc"         -> backbone.fc is a single Linear (ResNet style)
# head_type="classifier" -> backbone.classifier is [Dropout, Linear] (EfficientNet style)
# ---------------------------------------------------------------------------

_ARCH_REGISTRY = {
    "resnet18": {
        "constructor": models.resnet18,
        "weights":     ResNet18_Weights.IMAGENET1K_V1,
        "head_type":   "fc",
    },
    "resnet50": {
        "constructor": models.resnet50,
        "weights":     ResNet50_Weights.IMAGENET1K_V1,
        "head_type":   "fc",
    },
    "efficientnet_b3": {
        "constructor": models.efficientnet_b3,
        "weights":     EfficientNet_B3_Weights.IMAGENET1K_V1,
        "head_type":   "classifier",
    },
    "efficientnet_b4": {
        "constructor": models.efficientnet_b4,
        "weights":     EfficientNet_B4_Weights.IMAGENET1K_V1,
        "head_type":   "classifier",
    },
}


def _replace_head(
    backbone: nn.Module,
    head_type: str,
    num_classes: int,
    dropout_p: float,
) -> nn.Module:
    """
    Swap the pre-trained classification head for a new one with *num_classes* outputs.

    ResNet  : backbone.fc       = [Dropout?] + Linear(in_features, num_classes)
    EffNet  : backbone.classifier = [Dropout, Linear(in_features, num_classes)]
    """
    if head_type == "fc":
        in_features = backbone.fc.in_features
        layers: list = []
        if dropout_p > 0.0:
            layers.append(nn.Dropout(p=dropout_p))
        layers.append(nn.Linear(in_features, num_classes))
        backbone.fc = nn.Sequential(*layers)

    elif head_type == "classifier":
        in_features = backbone.classifier[1].in_features
        # Keep the original dropout rate (EfficientNet default 0.3) unless overridden
        drop_p = dropout_p if dropout_p > 0.0 else 0.3
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=drop_p),
            nn.Linear(in_features, num_classes),
        )

    else:
        raise ValueError(f"Unknown head_type '{head_type}'")

    return backbone


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class SkinLesionClassifier(nn.Module):
    """
    Pretrained backbone with a replaced classification head.

    Parameters
    ----------
    arch : str
        One of: resnet18, resnet50, efficientnet_b3, efficientnet_b4.
    num_classes : int
        Number of output classes (default 7 for HAM10000).
    pretrained : bool
        Whether to load ImageNet weights for the backbone.
    dropout_p : float
        Dropout probability before the final FC/classifier layer (0 = use arch default).
    """

    def __init__(
        self,
        arch: str = "resnet18",
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()

        if arch not in _ARCH_REGISTRY:
            raise ValueError(
                f"arch must be one of {list(_ARCH_REGISTRY)}; got '{arch}'"
            )

        cfg = _ARCH_REGISTRY[arch]
        weights = cfg["weights"] if pretrained else None
        backbone = cfg["constructor"](weights=weights)

        backbone = _replace_head(backbone, cfg["head_type"], num_classes, dropout_p)

        self.backbone  = backbone
        self.arch      = arch
        self.head_type = cfg["head_type"]

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    # ------------------------------------------------------------------
    def freeze_backbone(self) -> None:
        """Freeze all layers except the final head (useful for warm-up)."""
        head_prefix = "fc" if self.head_type == "fc" else "classifier"
        for name, param in self.backbone.named_parameters():
            if not name.startswith(head_prefix):
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    # ------------------------------------------------------------------
    @property
    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------
    def gradcam_target_layer(self) -> nn.Module:
        """
        Return the last convolutional feature block — used as Grad-CAM target.

        ResNet  : layer4 (last residual block)
        EffNet  : features[-1] (final 1×1 conv expanding to 1280/1792 channels)
        """
        if self.arch.startswith("resnet"):
            return self.backbone.layer4
        elif self.arch.startswith("efficientnet"):
            return self.backbone.features[-1]
        else:
            raise NotImplementedError(f"gradcam_target_layer not defined for '{self.arch}'")


# ---------------------------------------------------------------------------
# Convenience constructor
# ---------------------------------------------------------------------------

def build_model(
    arch: str = "resnet18",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout_p: float = 0.0,
) -> SkinLesionClassifier:
    """Preferred entry point from main.py / train.py."""
    model = SkinLesionClassifier(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_p=dropout_p,
    )
    print(
        f"Model: {arch}  |  pretrained={pretrained}  "
        f"|  trainable params: {model.num_trainable_params:,}"
    )
    return model
