"""
Training loop for segmentation models.

Usage (from main.py)
--------------------
    trainer = Trainer(model, train_loader, val_loader, config)
    history = trainer.fit()
"""

import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .losses import CombinedLoss, build_loss
from .metrics import batch_metrics, mean_metrics


class Trainer:
    """
    Parameters
    ----------
    model        : segmentation model (UNet / UNetPlusPlus)
    train_loader : DataLoader
    val_loader   : DataLoader
    ckpt_dir     : directory to save best checkpoint
    device       : "cuda" | "mps" | "cpu"
    lr           : initial learning rate
    weight_decay : L2 regularisation
    num_epochs   : total training epochs
    loss_name    : "combined" | "dice" | "bce"
    bce_weight   : weight of BCE in combined loss
    experiment   : string tag for the checkpoint filename
    """

    def __init__(
        self,
        model:        nn.Module,
        train_loader,
        val_loader,
        ckpt_dir:     Path,
        device:       str  = "cpu",
        lr:           float = 1e-4,
        weight_decay: float = 1e-5,
        num_epochs:   int  = 30,
        loss_name:    str  = "combined",
        bce_weight:   float = 0.5,
        experiment:   str  = "run",
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.ckpt_dir     = Path(ckpt_dir)
        self.device       = device
        self.num_epochs   = num_epochs
        self.experiment   = experiment

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min",
                                           factor=0.5, patience=5)
        self.loss_fn   = build_loss(loss_name, bce_weight)

        self.best_val_dice = 0.0
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "val_loss": [],
            "val_dice":   [], "val_iou":  [],
            "val_precision": [], "val_recall": [],
        }

    # ─── internal helpers ────────────────────────────────────────────────────

    def _step(self, batch):
        imgs, masks, *_ = batch
        imgs  = imgs.to(self.device)
        masks = masks.to(self.device)
        logits = self.model(imgs)

        if isinstance(self.loss_fn, CombinedLoss):
            loss, bce, dice = self.loss_fn(logits, masks)
        else:
            loss = self.loss_fn(logits, masks)

        return loss, logits, masks

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            loss, _, _ = self._step(batch)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _val_epoch(self):
        self.model.eval()
        total_loss = 0.0
        all_metrics: Dict[str, List[float]] = {
            k: [] for k in ["dice", "iou", "precision", "recall", "specificity"]
        }

        for batch in self.val_loader:
            loss, logits, masks = self._step(batch)
            total_loss += loss.item()
            m = batch_metrics(logits, masks, apply_sigmoid=True)
            for k in all_metrics:
                all_metrics[k].extend(m[k])

        avg_loss = total_loss / len(self.val_loader)
        avg_m    = mean_metrics(all_metrics)
        return avg_loss, avg_m

    # ─── public interface ────────────────────────────────────────────────────

    def fit(self) -> Dict[str, List[float]]:
        """Run training for num_epochs. Returns history dict."""
        print(f"\n{'─'*60}")
        print(f"Experiment : {self.experiment}")
        print(f"Device     : {self.device}")
        print(f"Epochs     : {self.num_epochs}")
        print(f"{'─'*60}")

        for epoch in range(1, self.num_epochs + 1):
            t0 = time.time()

            train_loss         = self._train_epoch()
            val_loss, val_m    = self._val_epoch()
            self.scheduler.step(val_loss)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_dice"].append(val_m["dice"])
            self.history["val_iou"].append(val_m["iou"])
            self.history["val_precision"].append(val_m["precision"])
            self.history["val_recall"].append(val_m["recall"])

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:03d}/{self.num_epochs}  "
                f"loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  "
                f"dice={val_m['dice']:.4f}  "
                f"iou={val_m['iou']:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # Save best checkpoint by val Dice
            if val_m["dice"] > self.best_val_dice:
                self.best_val_dice = val_m["dice"]
                ckpt_path = self.ckpt_dir / f"{self.experiment}_best.pth"
                torch.save({
                    "epoch":      epoch,
                    "state_dict": self.model.state_dict(),
                    "optimizer":  self.optimizer.state_dict(),
                    "val_dice":   val_m["dice"],
                    "val_iou":    val_m["iou"],
                }, ckpt_path)
                print(f"  ✓ checkpoint saved  (dice={val_m['dice']:.4f})")

        print(f"Best val Dice: {self.best_val_dice:.4f}")
        return self.history

    def load_best(self):
        """Load best checkpoint weights back into model."""
        ckpt_path = self.ckpt_dir / f"{self.experiment}_best.pth"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self.model.load_state_dict(ckpt["state_dict"])
            print(f"[Trainer] Loaded best checkpoint  "
                  f"(epoch {ckpt['epoch']}, dice={ckpt['val_dice']:.4f})")
        else:
            print(f"[Trainer] No checkpoint found at {ckpt_path}")
