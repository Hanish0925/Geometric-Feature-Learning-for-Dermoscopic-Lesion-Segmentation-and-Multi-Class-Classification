"""
Full evaluation pipeline for trained segmentation models.

Functions
---------
evaluate_model(model, loader, device, threshold)
    → (per_image_df, mean_metrics_dict, preds_np, gts_np, meta)

class_wise_metrics(per_image_df)
    → DataFrame of per-class mean Dice/IoU/Precision/Recall
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .metrics import compute_all


@torch.no_grad()
def evaluate_model(
    model:     nn.Module,
    loader,
    device:    str   = "cpu",
    threshold: float = 0.5,
) -> Tuple[pd.DataFrame, dict, np.ndarray, np.ndarray, dict]:
    """
    Run inference on an entire DataLoader and return evaluation results.

    Returns
    -------
    per_image_df  : DataFrame with one row per image (metrics + metadata)
    mean_m        : dict of mean metrics across all images
    preds_np      : (N, 1, H, W) float32 – sigmoid probabilities
    gts_np        : (N, 1, H, W) float32 – binary ground truth
    meta          : {"image_ids": [...], "labels": [...]}
    """
    model.eval()
    model.to(device)

    rows:    List[dict]       = []
    preds:   List[np.ndarray] = []
    gts:     List[np.ndarray] = []
    ids:     List[str]        = []
    labels:  List[str]        = []

    for batch in loader:
        imgs, masks, stems, lbls = batch
        imgs  = imgs.to(device)
        masks = masks.to(device)

        logits = model(imgs)
        probs  = torch.sigmoid(logits).cpu().numpy()     # (B, 1, H, W)
        masks_np = masks.cpu().numpy()                   # (B, 1, H, W)

        for i in range(len(stems)):
            p   = probs[i]       # (1, H, W)
            g   = masks_np[i]    # (1, H, W)
            m   = compute_all(p, g, threshold=threshold)
            m["image_id"] = stems[i]
            m["label"]    = lbls[i]
            rows.append(m)

            preds.append(p)
            gts.append(g)
            ids.append(stems[i])
            labels.append(lbls[i])

    per_image_df = pd.DataFrame(rows)
    mean_m = {
        "dice":        per_image_df["dice"].mean(),
        "iou":         per_image_df["iou"].mean(),
        "precision":   per_image_df["precision"].mean(),
        "recall":      per_image_df["recall"].mean(),
        "specificity": per_image_df["specificity"].mean(),
    }

    preds_np = np.stack(preds, axis=0)   # (N, 1, H, W)
    gts_np   = np.stack(gts,   axis=0)   # (N, 1, H, W)
    meta     = {"image_ids": ids, "labels": labels}

    return per_image_df, mean_m, preds_np, gts_np, meta


def class_wise_metrics(per_image_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-image metrics by diagnosis label.

    Returns
    -------
    DataFrame indexed by class label with columns:
      n, dice, iou, precision, recall, specificity
    """
    metric_cols = ["dice", "iou", "precision", "recall", "specificity"]
    rows = []
    for lbl in sorted(per_image_df["label"].unique()):
        sub = per_image_df[per_image_df["label"] == lbl]
        row = {"class": lbl, "n": len(sub)}
        for col in metric_cols:
            row[col] = round(sub[col].mean(), 4)
        rows.append(row)

    # Overall row
    row = {"class": "OVERALL", "n": len(per_image_df)}
    for col in metric_cols:
        row[col] = round(per_image_df[col].mean(), 4)
    rows.append(row)

    return pd.DataFrame(rows).set_index("class")


def save_metrics(
    per_image_df: pd.DataFrame,
    class_df:     pd.DataFrame,
    save_dir:     Path,
    experiment:   str = "baseline",
) -> None:
    """Save metric DataFrames as CSV files."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    per_image_df.to_csv(save_dir / f"{experiment}_per_image.csv",  index=False)
    class_df.to_csv(    save_dir / f"{experiment}_class_metrics.csv")
    print(f"[Evaluate] Metrics saved to {save_dir}")


def compare_experiments(
    results: Dict[str, dict],
    save_dir: Path,
) -> pd.DataFrame:
    """
    Build a comparison table from multiple experiment mean_metrics dicts.

    Parameters
    ----------
    results : { experiment_name: mean_metrics_dict }
    """
    df = pd.DataFrame(results).T
    df.index.name = "experiment"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_dir / "experiment_comparison.csv")
    print(f"[Evaluate] Comparison table saved.")
    print(df.round(4).to_string())
    return df
