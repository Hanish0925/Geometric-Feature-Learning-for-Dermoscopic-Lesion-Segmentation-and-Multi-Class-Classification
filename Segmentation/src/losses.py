"""
Loss functions for binary segmentation.

Classes
-------
DiceLoss        – 1 - Dice coefficient
BCELoss         – Binary Cross-Entropy (with logits)
CombinedLoss    – α·BCE + (1-α)·Dice
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss.

    L_dice = 1 - (2 * |P ∩ G| + ε) / (|P| + |G| + ε)

    Inputs are expected as raw logits (sigmoid is applied internally).
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, 1, H, W) – raw model output
        targets : (B, 1, H, W) – binary ground truth in {0, 1}
        """
        probs = torch.sigmoid(logits)

        # Flatten spatial dims
        probs   = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()


class BCELoss(nn.Module):
    """
    Binary cross-entropy on logits.
    Wraps nn.BCEWithLogitsLoss for convenience.
    """

    def __init__(self, pos_weight: float = None):
        super().__init__()
        pw = torch.tensor([pos_weight]) if pos_weight is not None else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets)


class CombinedLoss(nn.Module):
    """
    α · BCE + (1-α) · Dice

    Parameters
    ----------
    bce_weight : α  (default 0.5 → equal weighting)
    smooth     : smoothing for Dice
    """

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        assert 0.0 <= bce_weight <= 1.0
        self.bce_w    = bce_weight
        self.dice_w   = 1.0 - bce_weight
        self.bce_fn   = BCELoss()
        self.dice_fn  = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        bce  = self.bce_fn(logits, targets)
        dice = self.dice_fn(logits, targets)
        loss = self.bce_w * bce + self.dice_w * dice
        return loss, bce, dice


def build_loss(name: str = "combined", bce_weight: float = 0.5) -> nn.Module:
    """Factory – returns loss module by name."""
    if name == "dice":
        return DiceLoss()
    elif name == "bce":
        return BCELoss()
    elif name == "combined":
        return CombinedLoss(bce_weight=bce_weight)
    else:
        raise ValueError(f"Unknown loss '{name}'. Choose: dice | bce | combined")
