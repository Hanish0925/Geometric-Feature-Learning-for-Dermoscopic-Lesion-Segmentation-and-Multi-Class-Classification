"""
Entry point for the HAM10000 baseline experiment.

Usage
-----
# From the ACV_Case_Study root:
python -m ham10000.main

# Or with custom options:
python -m ham10000.main --epochs 20 --batch-size 32 --lr 1e-4 --patience 5
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import torch
import torch.nn as nn

# Ensure the package is importable regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ham10000.src.dataset import CLASS_NAMES, create_dataloaders
from ham10000.src.evaluate import run_evaluation
from ham10000.src.model import build_model
from ham10000.src.train import train
from ham10000.src.utils import compute_class_weights, get_device, load_checkpoint


# -------------------------------------------------------------------
# Paths  (relative to repo root ACV_Case_Study/)
# -------------------------------------------------------------------

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data", "archive")
CSV_PATH   = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
IMAGE_DIRS = [
    os.path.join(DATA_DIR, "HAM10000_images_part_1"),
    os.path.join(DATA_DIR, "HAM10000_images_part_2"),
]
RUNS_DIR        = os.path.join(BASE_DIR, "ham10000", "outputs", "runs")
CHECKPOINT_NAME = "best_model.pth"


def build_run_name(args: argparse.Namespace) -> str:
    """
    Generate a human-readable + timestamp run identifier.

    Format: {arch}_{aug|noaug}_{weighted|unweighted}_{YYYYMMDD_HHMMSS}
    Example: resnet50_aug_weighted_20260220_143022
    """
    aug_tag      = "aug"      if args.augment    else "noaug"
    weight_tag   = "unweighted" if args.no_weights else "weighted"
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{args.arch}_{aug_tag}_{weight_tag}_{timestamp}"


def latest_run_dir() -> str:
    """Return the most recently created run directory (used by --eval-only)."""
    if not os.path.isdir(RUNS_DIR):
        raise FileNotFoundError(f"No runs directory found at {RUNS_DIR}")
    runs = sorted(
        [d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d))]
    )
    if not runs:
        raise FileNotFoundError("No previous runs found. Train a model first.")
    return os.path.join(RUNS_DIR, runs[-1])


def save_config(args: argparse.Namespace, run_dir: str) -> None:
    """Write all CLI args to config.txt inside the run directory."""
    config_path = os.path.join(run_dir, "config.txt")
    with open(config_path, "w") as f:
        f.write("Run configuration\n")
        f.write("=" * 40 + "\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"  {k:<20s}: {v}\n")
    print(f"Config saved → {config_path}")


# -------------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HAM10000 baseline — ResNet18 + class-weighted CE"
    )
    parser.add_argument("--epochs",     type=int,   default=20,    help="max training epochs")
    parser.add_argument("--batch-size", type=int,   default=32,    help="DataLoader batch size")
    parser.add_argument("--lr",         type=float, default=1e-4,  help="Adam learning rate")
    parser.add_argument("--patience",   type=int,   default=5,     help="early stopping patience")
    parser.add_argument("--workers",    type=int,   default=4,     help="DataLoader num_workers")
    parser.add_argument("--arch",           type=str,   default="resnet18",
                        choices=["resnet18", "resnet50", "efficientnet_b3", "efficientnet_b4"],
                        help="backbone architecture")
    parser.add_argument("--augment",        action="store_true",      help="enable training augmentation")
    parser.add_argument("--no-weights",     action="store_true",      help="disable class weighting")
    parser.add_argument("--eval-only",      action="store_true",      help="skip training, load best ckpt")
    parser.add_argument("--resume",         action="store_true",      help="resume training from existing checkpoint")
    parser.add_argument("--run",            type=str,   default=None, help="run name to load for --eval-only / --resume (default: latest)")
    parser.add_argument("--sched-factor",   type=float, default=0.5, help="ReduceLROnPlateau reduction factor")
    parser.add_argument("--sched-patience", type=int,   default=2,   help="ReduceLROnPlateau patience (epochs)")
    return parser.parse_args()


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Resolve run directory
    # ------------------------------------------------------------------
    if args.eval_only or args.resume:
        run_dir = (
            os.path.join(RUNS_DIR, args.run) if args.run else latest_run_dir()
        )
        mode = "Eval-only" if args.eval_only else "Resume"
        print(f"\n{mode} mode — loading run: {os.path.basename(run_dir)}")
    else:
        run_name = build_run_name(args)
        run_dir  = os.path.join(RUNS_DIR, run_name)
        os.makedirs(run_dir, exist_ok=True)

    checkpoint_dir = os.path.join(run_dir, "checkpoints")

    print("\n" + "="*60)
    print(" HAM10000 Skin Lesion Classification")
    print("="*60)
    print(f"  Run dir      : {run_dir}")
    print(f"  Architecture : {args.arch}")
    print(f"  Augmentation : {'enabled' if args.augment else 'disabled'}")
    print(f"  Epochs    : {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch_size}")
    print(f"  Class weights: {'disabled' if args.no_weights else 'enabled'}")
    print(f"  LR scheduler : ReduceLROnPlateau(patience={args.sched_patience}, factor={args.sched_factor})")
    print("="*60 + "\n")

    # ------------------------------------------------------------------
    # 1. Device
    # ------------------------------------------------------------------
    device = get_device()

    # ------------------------------------------------------------------
    # 2. Data
    # ------------------------------------------------------------------
    train_loader, val_loader, test_loader, train_labels = create_dataloaders(
        csv_path=CSV_PATH,
        image_dirs=IMAGE_DIRS,
        batch_size=args.batch_size,
        num_workers=args.workers,
        augment=args.augment,
    )

    # ------------------------------------------------------------------
    # 3. Model
    # ------------------------------------------------------------------
    model = build_model(arch=args.arch, num_classes=len(CLASS_NAMES), pretrained=True)
    model = model.to(device)

    # ------------------------------------------------------------------
    # 4. Loss  (optionally class-weighted)
    # ------------------------------------------------------------------
    if args.no_weights:
        criterion = nn.CrossEntropyLoss()
        print("Loss: CrossEntropyLoss (unweighted)")
    else:
        class_weights = compute_class_weights(
            train_labels, num_classes=len(CLASS_NAMES), device=device
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Loss: CrossEntropyLoss (class-weighted)")

    # ------------------------------------------------------------------
    # 5. Optimizer + Scheduler
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.sched_factor,
        patience=args.sched_patience,
    )

    # ------------------------------------------------------------------
    # 6. Train  (or load checkpoint for eval-only mode)
    # ------------------------------------------------------------------
    history = None

    ckpt_path = os.path.join(checkpoint_dir, CHECKPOINT_NAME)

    if args.eval_only:
        load_checkpoint(ckpt_path, model, optimizer, device)

    elif args.resume:
        checkpoint = load_checkpoint(ckpt_path, model, optimizer, device)
        # Restore scheduler state if available
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("Scheduler state restored.")
        start_epoch   = checkpoint["epoch"] + 1
        prior_best    = checkpoint["val_loss"]
        if start_epoch > args.epochs:
            print(
                f"\nCheckpoint is already at epoch {checkpoint['epoch']} "
                f"which meets/exceeds --epochs {args.epochs}. Nothing to do.\n"
                f"Re-run with a higher --epochs value, e.g. --epochs {checkpoint['epoch'] + 10}"
            )
            return
        print(f"Resuming from epoch {start_epoch} → {args.epochs}  (best val_loss so far: {prior_best:.4f})")
        history = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=args.epochs,
            patience=args.patience,
            checkpoint_dir=checkpoint_dir,
            checkpoint_name=CHECKPOINT_NAME,
            scheduler=scheduler,
            start_epoch=start_epoch,
            best_val_loss=prior_best,
        )
        load_checkpoint(ckpt_path, model, device=device)

    else:
        save_config(args, run_dir)
        history = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=args.epochs,
            patience=args.patience,
            checkpoint_dir=checkpoint_dir,
            checkpoint_name=CHECKPOINT_NAME,
            scheduler=scheduler,
        )

        # Reload best weights for evaluation
        load_checkpoint(ckpt_path, model, device=device)

    # ------------------------------------------------------------------
    # 7. Evaluate on validation set first, then test set
    # ------------------------------------------------------------------
    print("\n--- Validation set ---")
    run_evaluation(
        model=model,
        loader=val_loader,
        device=device,
        class_names=CLASS_NAMES,
        output_dir=run_dir,
        split_name="val",
    )

    print("\n--- Test set ---")
    test_metrics = run_evaluation(
        model=model,
        loader=test_loader,
        device=device,
        class_names=CLASS_NAMES,
        history=history,
        output_dir=run_dir,
        split_name="test",
    )

    print("\n" + "="*60)
    print(" Final Test Metrics")
    print("="*60)
    for k, v in test_metrics.items():
        print(f"  {k:<15s}: {v:.4f}")
    print(f"\n  All outputs saved to: {run_dir}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
