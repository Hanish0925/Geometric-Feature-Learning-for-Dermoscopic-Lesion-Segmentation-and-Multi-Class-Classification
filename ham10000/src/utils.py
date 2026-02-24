"""
Shared utilities: device selection, class weights, checkpoint I/O.
"""

import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn


# -------------------------------------------------------------------
# Device selection
# -------------------------------------------------------------------

def get_device() -> torch.device:
    """
    Return the best available device in priority order:
      MPS (Apple Silicon) > CUDA > CPU
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        print("Device: Apple Silicon MPS")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("Device: CPU")
    return device


# -------------------------------------------------------------------
# Class weights
# -------------------------------------------------------------------

def compute_class_weights(
    labels: np.ndarray,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights and return as a tensor on *device*.

    w_c = N / (num_classes * count_c)

    This normalises so that the average weight across all samples is 1.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    n_total = counts.sum()
    weights = n_total / (num_classes * counts)
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    print("Class weights:")
    from .dataset import CLASS_NAMES
    for cls, w, c in zip(CLASS_NAMES, weights_tensor.cpu().numpy(), counts):
        print(f"  {cls:6s}  count={int(c):5d}  weight={w:.4f}")

    return weights_tensor


# -------------------------------------------------------------------
# Checkpoint helpers
# -------------------------------------------------------------------

def save_checkpoint(
    state: Dict,
    checkpoint_dir: str,
    filename: str = "best_model.pth",
) -> None:
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)
    print(f"Checkpoint saved → {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    """
    Load a checkpoint into *model* (and optionally *optimizer*).

    Returns the full checkpoint dict so the caller can read epoch / metrics.
    """
    map_location = device if device is not None else torch.device("cpu")
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"Checkpoint loaded ← {path}  (epoch {checkpoint.get('epoch', '?')})")
    return checkpoint


# -------------------------------------------------------------------
# Metrics aggregation helper
# -------------------------------------------------------------------

class AverageMeter:
    """Running mean — avoids storing all values in memory."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum   += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0

    def __repr__(self) -> str:
        return f"AverageMeter({self.name}: avg={self.avg:.4f})"
