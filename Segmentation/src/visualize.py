"""
Visualization utilities for segmentation results.

Functions
---------
overlay_mask          – blend predicted / GT mask onto image
save_overlay_grid     – grid of (image | GT | pred | overlay) rows
plot_training_curves  – loss and metric curves from history
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


# ImageNet un-normalisation constants
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def tensor_to_rgb(t: torch.Tensor) -> np.ndarray:
    """
    Convert a normalised (3, H, W) tensor back to uint8 (H, W, 3) RGB.
    """
    img = t.detach().cpu().numpy()
    img = img.transpose(1, 2, 0)          # (H, W, 3)
    img = img * _STD + _MEAN              # un-normalise
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    """Binary mask (H, W) or (1, H, W) → uint8 (H, W)."""
    if mask.ndim == 3:
        mask = mask[0]
    return (mask * 255).astype(np.uint8)


def overlay_mask(
    image:    np.ndarray,      # (H, W, 3) uint8 RGB
    mask:     np.ndarray,      # (H, W) binary float or uint8
    color:    Tuple[int,int,int] = (0, 255, 0),   # BGR actually for cv2
    alpha:    float = 0.4,
) -> np.ndarray:
    """
    Overlay a colour-tinted semi-transparent mask on the image.

    Returns uint8 (H, W, 3) RGB.
    """
    if mask.ndim == 3:
        mask = mask[0]
    binary = (mask > 0.5).astype(np.uint8)

    overlay = image.copy()
    # Convert colour to RGB order
    coloured = np.zeros_like(image)
    coloured[binary == 1] = color
    overlay = cv2.addWeighted(image, 1.0 - alpha, coloured, alpha, 0)
    # Draw contour
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Convert image to BGR for contour drawing, then back
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.drawContours(overlay_bgr, contours, -1, (255, 255, 0), 2)
    overlay = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    return overlay


def save_overlay_grid(
    images:     List[torch.Tensor],   # list of (3, H, W) normalised tensors
    gt_masks:   List[np.ndarray],     # list of (1, H, W) binary
    pred_masks: List[np.ndarray],     # list of (1, H, W) binary (after sigmoid + threshold)
    save_path:  Path,
    titles:     Optional[List[str]] = None,
    n_samples:  int = 8,
) -> None:
    """
    Save a figure with rows of: [Original | GT overlay | Pred overlay | Diff]

    Parameters
    ----------
    images, gt_masks, pred_masks  – equal-length lists (up to n_samples used)
    save_path  – output PNG path
    titles     – optional per-row title (e.g., image ID + class)
    """
    n = min(n_samples, len(images))
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]   # ensure 2-D

    col_headers = ["Original", "GT Overlay", "Pred Overlay", "Error Map"]
    for j, hdr in enumerate(col_headers):
        axes[0, j].set_title(hdr, fontsize=12, fontweight="bold")

    for i in range(n):
        img  = tensor_to_rgb(images[i])
        gt   = np.array(gt_masks[i])
        pred = np.array(pred_masks[i])

        gt_bin   = (gt > 0.5).astype(np.uint8)
        pred_bin = (pred > 0.5).astype(np.uint8)

        gt_ov   = overlay_mask(img, gt_bin,   color=(0, 200, 0),   alpha=0.4)
        pred_ov = overlay_mask(img, pred_bin, color=(255, 80, 0),  alpha=0.4)

        # Error map: green=TP, red=FP, blue=FN
        error = np.zeros((*img.shape[:2], 3), dtype=np.uint8)
        error[np.logical_and(pred_bin == 1, gt_bin == 1)] = [0, 200, 0]    # TP
        error[np.logical_and(pred_bin == 1, gt_bin == 0)] = [255, 0,   0]  # FP
        error[np.logical_and(pred_bin == 0, gt_bin == 1)] = [0, 0,   255]  # FN

        for j, frame in enumerate([img, gt_ov, pred_ov, error]):
            axes[i, j].imshow(frame)
            axes[i, j].axis("off")

        if titles and i < len(titles):
            axes[i, 0].set_ylabel(titles[i], fontsize=8, rotation=0,
                                  labelpad=60, va="center")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Visualize] saved overlay grid → {save_path}")


def plot_training_curves(
    history:   dict,
    save_path: Path,
    title:     str = "Training History",
) -> None:
    """
    Plot loss curves and metric curves from a Trainer history dict.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Loss
    ax = axes[0]
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], "b-o", ms=3, label="Train Loss")
    ax.plot(epochs, history["val_loss"],   "r-s", ms=3, label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Metrics
    ax = axes[1]
    for key, color, marker in [
        ("val_dice",      "green",  "o"),
        ("val_iou",       "blue",   "s"),
        ("val_precision", "orange", "^"),
        ("val_recall",    "purple", "v"),
    ]:
        if key in history:
            ax.plot(epochs, history[key], f"{color[0]}-{marker}",
                    ms=3, label=key.replace("val_", "").title())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Validation Metrics")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Visualize] saved training curves → {save_path}")


def plot_metric_comparison(
    results: dict,
    save_path: Path,
) -> None:
    """
    Bar chart comparing multiple experiments across metrics.

    Parameters
    ----------
    results : { experiment_label: {metric: value} }
    """
    import pandas as pd

    df = pd.DataFrame(results).T
    metrics = ["dice", "iou", "precision", "recall"]
    df = df[[c for c in metrics if c in df.columns]]

    ax = df.plot(kind="bar", figsize=(12, 6), colormap="tab10",
                 edgecolor="black", rot=30)
    ax.set_title("Metric Comparison Across Experiments", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Visualize] saved metric comparison → {save_path}")
