"""
Training loop with:
  - class-weighted CrossEntropyLoss
  - per-epoch train/val loss and accuracy tracking
  - best-checkpoint saving (by val loss)
  - early stopping (patience configurable)
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import AverageMeter, save_checkpoint


# -------------------------------------------------------------------
# Single epoch helpers
# -------------------------------------------------------------------

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    """
    Run one full pass over *loader*.

    If *optimizer* is provided the model is trained; otherwise eval mode.
    Returns (avg_loss, accuracy).
    """
    is_train = optimizer is not None
    model.train(is_train)

    loss_meter = AverageMeter("loss")
    correct = 0
    total   = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss   = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            loss_meter.update(loss.item(), n=images.size(0))
            preds    = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    accuracy = correct / total if total > 0 else 0.0
    return loss_meter.avg, accuracy


# -------------------------------------------------------------------
# Full training procedure
# -------------------------------------------------------------------

def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 20,
    patience: int = 5,
    checkpoint_dir: str = "outputs/checkpoints",
    checkpoint_name: str = "best_model.pth",
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    start_epoch: int = 1,
    best_val_loss: float = float("inf"),
) -> Dict[str, List[float]]:
    """
    Train *model* for up to *num_epochs* epochs with early stopping.

    Parameters
    ----------
    scheduler : optional LRScheduler
        If provided, stepped after each epoch on val_loss.
        Expected to be ReduceLROnPlateau or any epoch-level scheduler.
    start_epoch : int
        Epoch to start from (>1 when resuming a checkpoint).
    best_val_loss : float
        Best val loss seen so far (loaded from checkpoint when resuming).

    Returns
    -------
    history : dict with keys
        "train_loss", "val_loss", "train_acc", "val_acc", "lr"
    """
    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
        "lr":         [],
    }

    epochs_no_improve = 0
    best_epoch     = start_epoch - 1

    print(f"\n{'='*60}")
    if start_epoch > 1:
        print(f" Resuming from epoch {start_epoch} → {num_epochs} | patience={patience}")
        print(f" Carried best_val_loss={best_val_loss:.4f}")
    else:
        print(f" Training for up to {num_epochs} epochs | patience={patience}")
    print(f"{'='*60}")

    for epoch in range(start_epoch, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )

        elapsed = time.time() - t0

        # Step scheduler on val_loss
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
            new_lr = optimizer.param_groups[0]["lr"]
            if new_lr != current_lr:
                print(f"  LR reduced: {current_lr:.2e} → {new_lr:.2e}")
            current_lr = new_lr

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        improved = val_loss < best_val_loss
        marker   = " *" if improved else ""

        print(
            f"Epoch {epoch:3d}/{num_epochs} [{elapsed:5.1f}s]  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"lr={current_lr:.2e}{marker}"
        )

        if improved:
            best_val_loss = val_loss
            best_epoch    = epoch
            epochs_no_improve = 0
            ckpt = {
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss":             val_loss,
                "val_acc":              val_acc,
            }
            if scheduler is not None:
                ckpt["scheduler_state_dict"] = scheduler.state_dict()
            save_checkpoint(
                ckpt,
                checkpoint_dir=checkpoint_dir,
                filename=checkpoint_name,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"\nEarly stopping triggered at epoch {epoch} "
                    f"(best epoch: {best_epoch}, best val_loss: {best_val_loss:.4f})"
                )
                break

    print(f"\nTraining complete. Best val_loss={best_val_loss:.4f} at epoch {best_epoch}.")
    return history
