"""
Side-by-side analysis of two (or more) trained runs.

Generates:
  1. Confusion matrices   — one per model + a combined side-by-side figure
  2. Metric comparison table — accuracy / macro-F1 / weighted-F1 / per-class F1
  3. Grad-CAM overlays    — same test images visualised through each model
  4. Misclassification report — top confused pairs + disagreement analysis

Usage
-----
# Compare a specific resnet50 run vs a specific efficientnet_b4 run:
python -m ham10000.analyze \\
    --runs resnet50_aug_weighted_20260220_1512 efficientnet_b4_aug_weighted_YYYYMMDD_HHMMSS

# Auto-detect: finds the most recent run for each arch prefix:
python -m ham10000.analyze --archs resnet50 efficientnet_b4

# Skip Grad-CAM (fast comparison only):
python -m ham10000.analyze --archs resnet50 efficientnet_b4 --no-gradcam
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ham10000.src.dataset import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    build_image_lookup,
    load_and_split_metadata,
    get_val_transforms,
)
from ham10000.src.gradcam import GradCAM, generate_overlays
from ham10000.src.model import build_model
from ham10000.src.utils import get_device, load_checkpoint


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data", "archive")
CSV_PATH   = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
IMAGE_DIRS = [
    os.path.join(DATA_DIR, "HAM10000_images_part_1"),
    os.path.join(DATA_DIR, "HAM10000_images_part_2"),
]
RUNS_DIR   = os.path.join(BASE_DIR, "ham10000", "outputs", "runs")
OUT_DIR    = os.path.join(BASE_DIR, "ham10000", "outputs", "comparison")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def arch_from_run_name(run_name: str) -> str:
    """
    Extract architecture from run name.
    Format: {arch}_(aug|noaug)_(weighted|unweighted)_{timestamp}
    """
    m = re.match(r"^(.+?)_(aug|noaug)_", run_name)
    if m:
        return m.group(1)
    raise ValueError(f"Cannot parse arch from run name: '{run_name}'")


def latest_run_for_arch(arch: str) -> str:
    """Return the most recent run directory whose name starts with *arch*."""
    if not os.path.isdir(RUNS_DIR):
        raise FileNotFoundError(f"Runs directory not found: {RUNS_DIR}")
    candidates = sorted([
        d for d in os.listdir(RUNS_DIR)
        if os.path.isdir(os.path.join(RUNS_DIR, d)) and d.startswith(arch + "_")
    ])
    if not candidates:
        raise FileNotFoundError(
            f"No trained run found for arch='{arch}' in {RUNS_DIR}. "
            f"Train one first with: python -m ham10000.main --arch {arch} --augment"
        )
    return candidates[-1]


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    image_paths: List[str],
    true_labels: List[int],
    transform,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference over all images.

    Returns
    -------
    y_true    : (N,) int
    y_pred    : (N,) int
    y_probs   : (N, C) float  — softmax probabilities
    """
    model.eval()
    all_true, all_pred, all_probs = [], [], []

    for start in range(0, len(image_paths), batch_size):
        batch_paths  = image_paths[start : start + batch_size]
        batch_labels = true_labels[start : start + batch_size]

        tensors = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            tensors.append(transform(img))
        x = torch.stack(tensors).to(device)

        logits = model(x)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = np.argmax(probs, axis=1)

        all_true.extend(batch_labels)
        all_pred.extend(preds.tolist())
        all_probs.append(probs)

    return (
        np.array(all_true),
        np.array(all_pred),
        np.vstack(all_probs),
    )


# ---------------------------------------------------------------------------
# 1. Confusion matrices  (side-by-side)
# ---------------------------------------------------------------------------

def plot_side_by_side_cm(
    results: List[Dict],
    output_dir: str,
) -> None:
    """
    Save one figure with N confusion matrices arranged horizontally.
    Also saves individual PNGs per model.
    """
    os.makedirs(output_dir, exist_ok=True)
    n = len(results)

    fig, axes = plt.subplots(1, n, figsize=(9 * n, 7))
    if n == 1:
        axes = [axes]

    import seaborn as sns

    for ax, res in zip(axes, results):
        y_true, y_pred, label = res["y_true"], res["y_pred"], res["label"]
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            vmin=0.0, vmax=1.0, ax=ax, linewidths=0.5,
        )
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)
        acc = accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        ax.set_title(f"{label}\nAcc={acc:.3f}  Macro-F1={mf1:.3f}", fontsize=12)

        # Individual file
        ind_fig, ind_ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            vmin=0.0, vmax=1.0, ax=ind_ax, linewidths=0.5,
        )
        ind_ax.set_xlabel("Predicted", fontsize=11)
        ind_ax.set_ylabel("True",      fontsize=11)
        ind_ax.set_title(f"Confusion Matrix — {label}", fontsize=12)
        plt.tight_layout()
        ind_path = os.path.join(output_dir, f"cm_{label}.png")
        ind_fig.savefig(ind_path, dpi=150)
        plt.close(ind_fig)
        print(f"  Individual CM saved → {ind_path}")

    fig.suptitle("Confusion Matrix Comparison (row-normalised)", fontsize=14)
    plt.tight_layout()
    combined_path = os.path.join(output_dir, "confusion_matrices_comparison.png")
    fig.savefig(combined_path, dpi=150)
    plt.close(fig)
    print(f"  Combined CM saved → {combined_path}")


# ---------------------------------------------------------------------------
# 2. Metric comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(results: List[Dict], output_dir: str) -> str:
    """
    Build a plain-text table of per-model and per-class metrics.
    Returns the table string and saves it to *output_dir*.
    """
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for res in results:
        y_true, y_pred, label = res["y_true"], res["y_pred"], res["label"]
        acc  = accuracy_score(y_true, y_pred)
        mf1  = f1_score(y_true, y_pred, average="macro",    zero_division=0)
        wf1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        per_cls = f1_score(y_true, y_pred, average=None,   zero_division=0)
        rows.append({
            "label": label,
            "acc": acc, "macro_f1": mf1, "weighted_f1": wf1,
            "per_cls": per_cls,
        })

    # Header
    col_w = 34
    cls_w = 7
    header_line = (
        f"{'Model':<{col_w}} {'Acc':>6} {'MacroF1':>8} {'WgtF1':>7}  "
        + "  ".join(f"{c:>{cls_w}}" for c in CLASS_NAMES)
    )
    sep = "-" * len(header_line)

    lines = [
        "=" * len(header_line),
        "  Model Comparison — Test Set",
        "=" * len(header_line),
        header_line,
        sep,
    ]
    for row in rows:
        per = "  ".join(f"{v:>{cls_w}.4f}" for v in row["per_cls"])
        lines.append(
            f"{row['label']:<{col_w}} {row['acc']:>6.4f} {row['macro_f1']:>8.4f} "
            f"{row['weighted_f1']:>7.4f}  {per}"
        )
    lines += [sep, ""]

    # Delta row (if exactly 2 models)
    if len(rows) == 2:
        r0, r1 = rows[0], rows[1]
        delta_acc = r1["acc"] - r0["acc"]
        delta_mf1 = r1["macro_f1"] - r0["macro_f1"]
        delta_wf1 = r1["weighted_f1"] - r0["weighted_f1"]
        delta_per = r1["per_cls"] - r0["per_cls"]
        per_delta = "  ".join(f"{v:+{cls_w}.4f}" for v in delta_per)
        delta_label = f"Δ ({r1['label']} − {r0['label']})"
        lines.append(
            f"{delta_label:<{col_w}} {delta_acc:+6.4f} {delta_mf1:+8.4f} "
            f"{delta_wf1:+7.4f}  {per_delta}"
        )
        lines += [sep, ""]

    table = "\n".join(lines)
    print("\n" + table)

    path = os.path.join(output_dir, "comparison_table.txt")
    with open(path, "w") as f:
        f.write(table)
    print(f"  Comparison table saved → {path}")
    return table


# ---------------------------------------------------------------------------
# 3. Misclassification report
# ---------------------------------------------------------------------------

def build_misclassification_report(
    results: List[Dict],
    output_dir: str,
    top_n: int = 5,
) -> None:
    """
    Write a structured text report covering:
      - Per-model confusion pair analysis (top confused classes)
      - Disagreement analysis: cases where the models differ
    """
    os.makedirs(output_dir, exist_ok=True)
    lines = []

    def section(title: str) -> None:
        lines.extend(["", "=" * 60, f"  {title}", "=" * 60])

    # --- Per-model confusion pairs ---
    for res in results:
        y_true, y_pred, label = res["y_true"], res["y_pred"], res["label"]
        section(f"Misclassification Analysis — {label}")

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
        misclass_counts = []
        for ti in range(len(CLASS_NAMES)):
            for pi in range(len(CLASS_NAMES)):
                if ti != pi and cm[ti, pi] > 0:
                    misclass_counts.append((cm[ti, pi], CLASS_NAMES[ti], CLASS_NAMES[pi]))
        misclass_counts.sort(reverse=True)

        lines.append(f"\n  Top {top_n} confusion pairs (true → predicted):")
        lines.append(f"  {'True':>8}  {'Predicted':>10}  {'Count':>6}  {'% of true class':>16}")
        lines.append("  " + "-" * 46)
        for cnt, true_cls, pred_cls in misclass_counts[:top_n]:
            ti = CLASS_NAMES.index(true_cls)
            total_true = int(cm[ti].sum())
            pct = cnt / total_true * 100 if total_true > 0 else 0.0
            lines.append(
                f"  {true_cls:>8}  {pred_cls:>10}  {cnt:>6}  {pct:>15.1f}%"
            )

        # Per-class recall / miss-rate
        lines.append(f"\n  Per-class recall and miss-rate:")
        lines.append(f"  {'Class':>8}  {'Recall':>7}  {'Miss-rate':>10}  {'Support':>8}")
        lines.append("  " + "-" * 42)
        for ci, cname in enumerate(CLASS_NAMES):
            support = int(cm[ci].sum())
            recall  = cm[ci, ci] / support if support > 0 else 0.0
            miss    = 1.0 - recall
            lines.append(
                f"  {cname:>8}  {recall:>7.4f}  {miss:>10.4f}  {support:>8}"
            )

    # --- Disagreement analysis (only if exactly 2 models) ---
    if len(results) == 2:
        r0, r1 = results[0], results[1]
        y_true = r0["y_true"]  # same test set for both

        # Samples correct in r0 but wrong in r1
        correct_r0 = r0["y_pred"] == y_true
        correct_r1 = r1["y_pred"] == y_true
        r0_only = correct_r0 & ~correct_r1
        r1_only = correct_r1 & ~correct_r0
        both_wrong = ~correct_r0 & ~correct_r1
        both_right = correct_r0 & correct_r1

        section("Disagreement Analysis")
        lines.append(f"\n  Total test samples: {len(y_true)}")
        lines.append(f"  Both correct          : {both_right.sum():5d}  ({both_right.mean()*100:.1f}%)")
        lines.append(f"  {r0['label']} only correct : {r0_only.sum():5d}  ({r0_only.mean()*100:.1f}%)")
        lines.append(f"  {r1['label']} only correct : {r1_only.sum():5d}  ({r1_only.mean()*100:.1f}%)")
        lines.append(f"  Both wrong            : {both_wrong.sum():5d}  ({both_wrong.mean()*100:.1f}%)")

        # Where does each model uniquely fail?
        for unique_wrong, wrong_model in [(r0_only, r0["label"]), (r1_only, r1["label"])]:
            if unique_wrong.sum() == 0:
                continue
            lines.append(f"\n  Classes where only {wrong_model} fails:")
            idxs = np.where(unique_wrong)[0]
            class_counts: Dict[str, int] = defaultdict(int)
            for i in idxs:
                class_counts[CLASS_NAMES[y_true[i]]] += 1
            for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
                lines.append(f"    {cls:>8}: {cnt} samples")

    lines.append("")
    report = "\n".join(lines)
    print(report)

    path = os.path.join(output_dir, "misclassification_report.txt")
    with open(path, "w") as f:
        f.write(report)
    print(f"\n  Misclassification report saved → {path}")


# ---------------------------------------------------------------------------
# 4. Grad-CAM overlays
# ---------------------------------------------------------------------------

def run_gradcam_for_results(
    results: List[Dict],
    image_paths: List[str],
    true_labels: List[int],
    gradcam_dir: str,
    n_per_class: int = 3,
) -> None:
    """
    For each model in *results*, generate Grad-CAM overlays for *n_per_class*
    samples from each class (preferring correctly predicted ones first).
    """
    transform = get_val_transforms()

    # Select sample indices: n_per_class per class
    selected: Dict[int, List[int]] = defaultdict(list)
    for i, label in enumerate(true_labels):
        if len(selected[label]) < n_per_class:
            selected[label].append(i)

    sample_idxs = sorted([i for idxs in selected.values() for i in idxs])
    sel_paths  = [image_paths[i] for i in sample_idxs]
    sel_labels = [true_labels[i] for i in sample_idxs]

    for res in results:
        model       = res["model"]
        arch        = res["arch"]
        label       = res["label"]
        pred_labels = res["y_pred"][sample_idxs].tolist()

        print(f"\n  Grad-CAM: {label}  ({len(sel_paths)} samples) ...")
        target_layer = model.gradcam_target_layer()
        gcam = GradCAM(model, target_layer)

        # Pre-load tensors
        tensors = []
        for path in sel_paths:
            img = Image.open(path).convert("RGB")
            tensors.append(transform(img))

        model_dir = os.path.join(gradcam_dir, label.replace(" ", "_"))
        generate_overlays(
            gradcam=gcam,
            image_paths=sel_paths,
            tensor_inputs=tensors,
            true_labels=sel_labels,
            pred_labels=pred_labels,
            class_names=CLASS_NAMES,
            output_dir=model_dir,
            run_label=label,
        )
        gcam.remove_hooks()

    # Side-by-side comparison panels (same images, both models)
    if len(results) == 2:
        print("\n  Generating side-by-side overlay panels ...")
        _side_by_side_overlays(results, sel_paths, sel_labels, transform, gradcam_dir)


def _side_by_side_overlays(
    results: List[Dict],
    image_paths: List[str],
    true_labels: List[int],
    transform,
    output_dir: str,
) -> None:
    """
    For each sample, create a 4-panel figure:
    Original | Model-A overlay | Model-B overlay | (label info)
    """
    comp_dir = os.path.join(output_dir, "side_by_side")
    os.makedirs(comp_dir, exist_ok=True)

    # Build GradCAM objects and pre-compute maps
    gcams = []
    for res in results:
        gcams.append(GradCAM(res["model"], res["model"].gradcam_target_layer()))

    for idx, (path, true) in enumerate(zip(image_paths, true_labels)):
        orig_pil = Image.open(path).convert("RGB")
        tensor   = transform(orig_pil).unsqueeze(0)

        overlays = []
        pred_names = []
        for gcam, res in zip(gcams, results):
            cam, pred_idx = gcam.compute(tensor)
            from ham10000.src.gradcam import make_overlay
            overlays.append(make_overlay(orig_pil, cam))
            pred_names.append(CLASS_NAMES[pred_idx])

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(orig_pil.resize((224, 224)))
        axes[0].set_title("Original", fontsize=10)
        axes[0].axis("off")
        for i, (ov, res, pn) in enumerate(zip(overlays, results, pred_names)):
            axes[i + 1].imshow(ov)
            axes[i + 1].set_title(f"{res['label']}\nPred: {pn}", fontsize=10)
            axes[i + 1].axis("off")

        fig.suptitle(
            f"True: {CLASS_NAMES[true]}",
            fontsize=12, fontweight="bold",
        )
        plt.tight_layout()
        fname = f"{CLASS_NAMES[true]}_{idx:03d}.png"
        fig.savefig(os.path.join(comp_dir, fname), dpi=120, bbox_inches="tight")
        plt.close(fig)

    for gcam in gcams:
        gcam.remove_hooks()

    print(f"  Side-by-side panels saved → {comp_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two trained HAM10000 runs side-by-side."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--runs", nargs="+", metavar="RUN_NAME",
        help="Explicit run directory names (inside outputs/runs/). "
             "E.g.: resnet50_aug_weighted_20260220_1512 efficientnet_b4_aug_weighted_YYYYMMDD",
    )
    group.add_argument(
        "--archs", nargs="+", default=["resnet50", "efficientnet_b4"],
        metavar="ARCH",
        help="Auto-select the latest run for each arch (default: resnet50 efficientnet_b4)",
    )
    parser.add_argument("--n-samples",  type=int, default=3,
                        help="Grad-CAM samples per class (default 3)")
    parser.add_argument("--no-gradcam", action="store_true",
                        help="Skip Grad-CAM overlay generation")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Resolve run names
    # ------------------------------------------------------------------
    if args.runs:
        run_names = args.runs
    else:
        run_names = []
        for arch in args.archs:
            run_name = latest_run_for_arch(arch)
            print(f"  Auto-selected run for {arch}: {run_name}")
            run_names.append(run_name)

    # ------------------------------------------------------------------
    # Output directory  (named after the runs being compared)
    # ------------------------------------------------------------------
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    label_str = "_vs_".join(run_names)
    comp_dir  = os.path.join(OUT_DIR, f"{ts}_{label_str[:60]}")
    os.makedirs(comp_dir, exist_ok=True)
    print(f"\nComparison output → {comp_dir}")

    # ------------------------------------------------------------------
    # Load test data (same seed=42 split as training)
    # ------------------------------------------------------------------
    print("\nLoading test set ...")
    _, _, test_df = load_and_split_metadata(CSV_PATH, seed=42)
    image_lookup  = build_image_lookup(IMAGE_DIRS)
    transform     = get_val_transforms()
    device        = get_device()

    image_paths = [
        image_lookup[row["image_id"]]
        for _, row in test_df.iterrows()
    ]
    true_labels = [CLASS_TO_IDX[row["dx"]] for _, row in test_df.iterrows()]

    # ------------------------------------------------------------------
    # Load each model and collect predictions
    # ------------------------------------------------------------------
    results = []
    for run_name in run_names:
        arch = arch_from_run_name(run_name)
        ckpt_path = os.path.join(RUNS_DIR, run_name, "checkpoints", "best_model.pth")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        print(f"\nLoading model: {run_name}  (arch={arch})")
        model = build_model(arch=arch, num_classes=len(CLASS_NAMES), pretrained=False)
        load_checkpoint(ckpt_path, model, device=device)
        model = model.to(device).eval()

        print(f"  Running inference on {len(image_paths)} test samples ...")
        y_true, y_pred, y_probs = collect_predictions(
            model, image_paths, true_labels, transform, device, args.batch_size
        )

        results.append({
            "run_name": run_name,
            "arch":     arch,
            "label":    arch,   # short label for plots
            "model":    model,
            "y_true":   y_true,
            "y_pred":   y_pred,
            "y_probs":  y_probs,
        })

    # ------------------------------------------------------------------
    # 1. Confusion matrices
    # ------------------------------------------------------------------
    print("\n[1/4] Confusion matrices ...")
    plot_side_by_side_cm(results, output_dir=os.path.join(comp_dir, "plots"))

    # ------------------------------------------------------------------
    # 2. Metric comparison table
    # ------------------------------------------------------------------
    print("\n[2/4] Metric comparison table ...")
    build_comparison_table(results, output_dir=os.path.join(comp_dir, "reports"))

    # ------------------------------------------------------------------
    # 3. Misclassification report
    # ------------------------------------------------------------------
    print("\n[3/4] Misclassification report ...")
    build_misclassification_report(
        results, output_dir=os.path.join(comp_dir, "reports")
    )

    # ------------------------------------------------------------------
    # 4. Grad-CAM overlays
    # ------------------------------------------------------------------
    if not args.no_gradcam:
        print(f"\n[4/4] Grad-CAM overlays ({args.n_samples} samples per class) ...")
        run_gradcam_for_results(
            results=results,
            image_paths=image_paths,
            true_labels=true_labels,
            gradcam_dir=os.path.join(comp_dir, "gradcam"),
            n_per_class=args.n_samples,
        )
    else:
        print("\n[4/4] Grad-CAM skipped (--no-gradcam).")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(" Analysis complete")
    print("=" * 60)
    for res in results:
        acc = accuracy_score(res["y_true"], res["y_pred"])
        mf1 = f1_score(res["y_true"], res["y_pred"], average="macro", zero_division=0)
        print(f"  {res['label']:<25s}  Acc={acc:.4f}  Macro-F1={mf1:.4f}")
    print(f"\n  All outputs → {comp_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
