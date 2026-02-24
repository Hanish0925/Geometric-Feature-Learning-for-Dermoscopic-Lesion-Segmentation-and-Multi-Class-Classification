"""
Model evaluation utilities:
  - Collect predictions on any DataLoader
  - sklearn classification_report (per-class P/R/F1)
  - Normalised confusion matrix (seaborn heatmap)
  - Training-curve plots (loss + accuracy)
  - Summary metrics dict (accuracy, macro F1, weighted F1)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")   # headless — safe on macOS without a display loop
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)
from torch.utils.data import DataLoader


# -------------------------------------------------------------------
# Prediction collector
# -------------------------------------------------------------------

@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run *model* over all batches in *loader*.

    Returns
    -------
    y_true : np.ndarray, shape (N,)
    y_pred : np.ndarray, shape (N,)
    """
    model.eval()
    all_true: List[int] = []
    all_pred: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds  = logits.argmax(dim=1).cpu().numpy()
        all_true.extend(labels.numpy())
        all_pred.extend(preds)

    return np.array(all_true), np.array(all_pred)


# -------------------------------------------------------------------
# Metrics summary
# -------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """Return accuracy, macro-F1, and weighted-F1 as a dict."""
    return {
        "accuracy":    accuracy_score(y_true, y_pred),
        "macro_f1":    f1_score(y_true, y_pred, average="macro",    zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
) -> str:
    """
    Print and optionally save the sklearn classification report.
    Returns the report string.
    """
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print("\n" + "="*60)
    print("Classification Report")
    print("="*60)
    print(report)

    metrics = compute_metrics(y_true, y_pred, class_names)
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Macro F1   : {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)
            f.write(f"\nAccuracy   : {metrics['accuracy']:.4f}\n")
            f.write(f"Macro F1   : {metrics['macro_f1']:.4f}\n")
            f.write(f"Weighted F1: {metrics['weighted_f1']:.4f}\n")
        print(f"Report saved → {output_path}")

    return report


# -------------------------------------------------------------------
# Confusion matrix plot
# -------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: str,
    title: str = "Normalised Confusion Matrix",
) -> None:
    """
    Save a row-normalised confusion matrix heatmap to *output_path*.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label",      fontsize=12)
    ax.set_title(title,              fontsize=14)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved → {output_path}")


# -------------------------------------------------------------------
# Training curve plot
# -------------------------------------------------------------------

def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: str,
    title: str = "Training Curves",
) -> None:
    """
    Plot loss and accuracy side-by-side and save to *output_path*.

    *history* must contain keys: train_loss, val_loss, train_acc, val_acc.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # --- Loss ---
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="Train loss", marker="o", markersize=3)
    ax.plot(epochs, history["val_loss"],   label="Val loss",   marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], label="Train acc", marker="o", markersize=3)
    ax.plot(epochs, history["val_acc"],   label="Val acc",   marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved → {output_path}")


# -------------------------------------------------------------------
# One-stop evaluation runner
# -------------------------------------------------------------------

def run_evaluation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    history: Optional[Dict[str, List[float]]] = None,
    output_dir: str = "outputs",
    split_name: str = "test",
) -> Dict[str, float]:
    """
    Collect predictions, print report, save confusion matrix and (optionally)
    training curves.

    Returns the metrics dict.
    """
    y_true, y_pred = collect_predictions(model, loader, device)

    report_path = os.path.join(output_dir, "reports", f"{split_name}_report.txt")
    print_classification_report(y_true, y_pred, class_names, output_path=report_path)

    cm_path = os.path.join(output_dir, "plots", f"{split_name}_confusion_matrix.png")
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        output_path=cm_path,
        title=f"Normalised Confusion Matrix ({split_name})",
    )

    if history is not None:
        curves_path = os.path.join(output_dir, "plots", "training_curves.png")
        plot_training_curves(history, output_path=curves_path)

    return compute_metrics(y_true, y_pred, class_names)
