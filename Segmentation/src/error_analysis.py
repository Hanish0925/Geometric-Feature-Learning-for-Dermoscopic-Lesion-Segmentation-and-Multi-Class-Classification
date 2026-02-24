"""
Segmentation Error Analysis Module.

Identifies and categorises per-image errors:
  • Over-segmentation   – predicted area significantly exceeds GT area
  • Boundary leakage    – predicted boundary extends beyond GT boundary
  • Missed lesion       – large GT region absent from prediction

Also computes a per-class breakdown and generates a comprehensive HTML report
that compares GT vs predicted mask with Grad-CAM activation.

Functions
---------
classify_errors(pred_bin, gt_bin)     → dict of error flags + metrics
analyse_dataset(preds, gts, ...)      → DataFrame of per-image errors
generate_report(df, ...)              → saves HTML + summary CSV
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


EPS = 1e-7


# ─── Per-image error classification ──────────────────────────────────────────


def classify_errors(
    pred_bin: np.ndarray,          # (H, W) binary {0,1}
    gt_bin:   np.ndarray,          # (H, W) binary {0,1}
    over_seg_threshold:   float = 2.0,   # pred_area / gt_area
    leakage_threshold:    float = 0.25,  # FP pixels outside dilated GT / pred_area
    missed_threshold:     float = 0.3,   # FN / gt_area
) -> Dict:
    """
    Classify a single prediction into error categories.

    Returns
    -------
    dict with keys:
      pred_area, gt_area, dice, iou,
      over_segmented, boundary_leakage, missed_lesion,
      fp_ratio, fn_ratio, fp_outside_ratio
    """
    pred = pred_bin.astype(np.float32).ravel()
    gt   = gt_bin.astype(np.float32).ravel()

    pred_area = pred.sum()
    gt_area   = gt.sum()

    tp = (pred * gt).sum()
    fp = pred.sum() - tp
    fn = gt.sum()   - tp

    dice = float((2 * tp + EPS) / (pred_area + gt_area + EPS))
    iou  = float((tp + EPS) / (pred_area + gt_area - tp + EPS))

    # Over-segmentation: pred much bigger than GT
    area_ratio = float((pred_area + EPS) / (gt_area + EPS))
    over_seg   = area_ratio > over_seg_threshold

    # Boundary leakage: FP pixels that lie outside a dilated version of GT
    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    gt_2d     = gt_bin.astype(np.uint8)
    dilated   = cv2.dilate(gt_2d, kernel, iterations=1)
    fp_map    = (pred_bin == 1) & (gt_2d == 0)
    fp_outside = (fp_map & (dilated == 0)).sum()
    fp_outside_ratio = float((fp_outside + EPS) / (pred_area + EPS))
    leakage    = fp_outside_ratio > leakage_threshold

    # Missed lesion: large GT region not predicted
    fn_ratio   = float((fn + EPS) / (gt_area + EPS))
    missed     = fn_ratio > missed_threshold

    return {
        "pred_area":         int(pred_area),
        "gt_area":           int(gt_area),
        "area_ratio":        round(area_ratio, 3),
        "dice":              round(dice, 4),
        "iou":               round(iou, 4),
        "fp_ratio":          round(float((fp + EPS) / (pred_area + EPS)), 4),
        "fn_ratio":          round(fn_ratio, 4),
        "fp_outside_ratio":  round(fp_outside_ratio, 4),
        "over_segmented":    over_seg,
        "boundary_leakage":  leakage,
        "missed_lesion":     missed,
    }


# ─── Dataset-level analysis ───────────────────────────────────────────────────


def analyse_dataset(
    pred_masks:  np.ndarray,       # (N, 1, H, W) or (N, H, W) probabilities
    gt_masks:    np.ndarray,       # (N, 1, H, W) or (N, H, W) binary
    image_ids:   List[str],
    labels:      List[str],
    threshold:   float = 0.5,
) -> pd.DataFrame:
    """
    Run classify_errors() on every image.

    Returns
    -------
    pd.DataFrame with one row per image.
    """
    rows = []
    for i in range(len(image_ids)):
        pred_p = pred_masks[i]
        gt_p   = gt_masks[i]

        if pred_p.ndim == 3:
            pred_p = pred_p[0]
        if gt_p.ndim == 3:
            gt_p = gt_p[0]

        pred_bin = (pred_p >= threshold).astype(np.uint8)
        gt_bin   = (gt_p   >= threshold).astype(np.uint8)

        err = classify_errors(pred_bin, gt_bin)
        err["image_id"] = image_ids[i]
        err["label"]    = labels[i]
        rows.append(err)

    df = pd.DataFrame(rows)
    cols = ["image_id", "label", "dice", "iou",
            "pred_area", "gt_area", "area_ratio",
            "fp_ratio", "fn_ratio", "fp_outside_ratio",
            "over_segmented", "boundary_leakage", "missed_lesion"]
    return df[cols]


# ─── Error visualisation ──────────────────────────────────────────────────────


def plot_error_examples(
    images:     List[np.ndarray],   # (H, W, 3) uint8 RGB
    gt_masks:   List[np.ndarray],   # (H, W) binary
    pred_masks: List[np.ndarray],   # (H, W) binary
    error_types: List[str],         # "over_seg" | "boundary_leakage" | "missed"
    image_ids:  List[str],
    save_path:  Path,
    n_per_type: int = 3,
) -> None:
    """
    For each error type, show n_per_type example panels.
    """
    type_map = {
        "over_seg":         ("Over-Segmentation",  "#e74c3c"),
        "boundary_leakage": ("Boundary Leakage",   "#e67e22"),
        "missed":           ("Missed Lesion",      "#3498db"),
    }

    # Group indices by error type
    groups: Dict[str, List[int]] = {k: [] for k in type_map}
    for i, et in enumerate(error_types):
        if et in groups:
            groups[et].append(i)

    n_rows = sum(min(n_per_type, len(idxs)) for idxs in groups.values())
    if n_rows == 0:
        return

    fig, axes = plt.subplots(n_rows, 3, figsize=(12, 4 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    row = 0
    for etype, (label, color) in type_map.items():
        for j, idx in enumerate(groups[etype][:n_per_type]):
            img  = images[idx]
            gt   = gt_masks[idx]
            pred = pred_masks[idx]

            # Error map
            err_map = np.zeros((*img.shape[:2], 3), dtype=np.uint8)
            err_map[(pred == 1) & (gt == 1)] = [0, 200, 0]
            err_map[(pred == 1) & (gt == 0)] = [255, 0,   0]
            err_map[(pred == 0) & (gt == 1)] = [0,   0, 255]

            axes[row, 0].imshow(img)
            axes[row, 0].set_title(f"{image_ids[idx]}", fontsize=8)
            axes[row, 0].axis("off")

            # GT + pred contours
            vis = img.copy()
            cnts_gt, _   = cv2.findContours(gt.astype(np.uint8),
                                             cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts_pred, _ = cv2.findContours(pred.astype(np.uint8),
                                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
            cv2.drawContours(vis_bgr, cnts_gt,   -1, (0, 255, 0), 2)    # GT green
            cv2.drawContours(vis_bgr, cnts_pred, -1, (0, 165, 255), 2)  # Pred orange
            vis = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
            axes[row, 1].imshow(vis)
            axes[row, 1].set_title(f"{label}", fontsize=8, color=color, fontweight="bold")
            axes[row, 1].axis("off")

            axes[row, 2].imshow(err_map)
            axes[row, 2].set_title("Error (G=TP R=FP B=FN)", fontsize=8)
            axes[row, 2].axis("off")

            row += 1

    col_hdrs = ["Original", "GT (green) vs Pred (orange)", "Error Map"]
    for j, hdr in enumerate(col_hdrs):
        axes[0, j].set_title(hdr, fontsize=10, fontweight="bold")

    plt.suptitle("Segmentation Error Examples", fontsize=13, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[ErrorAnalysis] saved error examples → {save_path}")


# ─── Summary statistics ───────────────────────────────────────────────────────


def error_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-class error rate summary."""
    rows = []
    for lbl in sorted(df["label"].unique()):
        sub = df[df["label"] == lbl]
        n = len(sub)
        rows.append({
            "class":               lbl,
            "n_samples":           n,
            "mean_dice":           round(sub["dice"].mean(), 4),
            "mean_iou":            round(sub["iou"].mean(), 4),
            "pct_over_seg":        round(sub["over_segmented"].mean() * 100, 1),
            "pct_boundary_leak":   round(sub["boundary_leakage"].mean() * 100, 1),
            "pct_missed":          round(sub["missed_lesion"].mean() * 100, 1),
        })
    return pd.DataFrame(rows)


# ─── HTML report ─────────────────────────────────────────────────────────────


def generate_report(
    df:        pd.DataFrame,
    summary:   pd.DataFrame,
    save_dir:  Path,
    experiment: str = "baseline",
) -> Path:
    """
    Save:
      – {experiment}_per_image.csv
      – {experiment}_class_summary.csv
      – {experiment}_error_report.html  (GT vs prediction comparison)

    Returns path to HTML report.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    csv_img = save_dir / f"{experiment}_per_image.csv"
    csv_cls = save_dir / f"{experiment}_class_summary.csv"
    html_path = save_dir / f"{experiment}_error_report.html"

    df.to_csv(csv_img, index=False)
    summary.to_csv(csv_cls, index=False)

    # ── HTML report ──────────────────────────────────────────────────────
    total = len(df)
    n_over = int(df["over_segmented"].sum())
    n_leak = int(df["boundary_leakage"].sum())
    n_miss = int(df["missed_lesion"].sum())

    summary_html = summary.to_html(index=False, classes="table table-bordered",
                                   border=0, float_format="{:.4f}".format)
    df_html = df.head(50).to_html(index=False, classes="table table-striped",
                                  border=0, float_format="{:.4f}".format)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Segmentation Error Report – {experiment}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 40px; background:#f8f9fa; color:#333; }}
  h1   {{ color:#2c3e50; }}
  h2   {{ color:#34495e; border-bottom:2px solid #3498db; padding-bottom:6px; }}
  .card {{ background:#fff; border-radius:8px; padding:20px; margin:20px 0;
           box-shadow:0 2px 8px rgba(0,0,0,.1); }}
  .metric {{ display:inline-block; background:#3498db; color:#fff; border-radius:6px;
             padding:10px 20px; margin:8px; font-size:1.1em; text-align:center; }}
  .red    {{ background:#e74c3c; }}
  .orange {{ background:#e67e22; }}
  .blue   {{ background:#2980b9; }}
  table   {{ border-collapse:collapse; width:100%; font-size:0.9em; }}
  th      {{ background:#2c3e50; color:#fff; padding:8px; text-align:left; }}
  td      {{ padding:6px 8px; border:1px solid #ddd; }}
  tr:nth-child(even) {{ background:#f2f2f2; }}
</style>
</head>
<body>
<h1>Segmentation Error Analysis Report</h1>
<p><strong>Experiment:</strong> {experiment} &nbsp;|&nbsp;
   <strong>Total images analysed:</strong> {total}</p>

<div class="card">
  <h2>Error Summary</h2>
  <div class="metric"       >Total Samples<br><strong>{total}</strong></div>
  <div class="metric red"   >Over-Segmented<br><strong>{n_over} ({n_over/total*100:.1f}%)</strong></div>
  <div class="metric orange">Boundary Leakage<br><strong>{n_leak} ({n_leak/total*100:.1f}%)</strong></div>
  <div class="metric blue"  >Missed Lesion<br><strong>{n_miss} ({n_miss/total*100:.1f}%)</strong></div>
</div>

<div class="card">
  <h2>Error Definitions</h2>
  <ul>
    <li><strong>Over-Segmentation:</strong> Predicted area ≥ 2× the ground-truth area (area ratio &gt; 2.0).</li>
    <li><strong>Boundary Leakage:</strong> &gt;25% of predicted foreground pixels lie outside a dilated GT region,
        indicating the boundary has leaked into the background.</li>
    <li><strong>Missed Lesion:</strong> &gt;30% of GT foreground pixels are absent from the prediction
        (high false-negative rate).</li>
  </ul>
  <p><em>Note: Multiple errors can co-occur in the same image.</em></p>
</div>

<div class="card">
  <h2>Per-Class Error Summary</h2>
  {summary_html}
</div>

<div class="card">
  <h2>Per-Image Results (first 50)</h2>
  {df_html}
</div>

<p style="color:#aaa; font-size:0.85em">
  Generated by week2_segmentation error_analysis.py
</p>
</body>
</html>"""

    html_path.write_text(html)
    print(f"[ErrorAnalysis] saved report → {html_path}")
    print(f"[ErrorAnalysis] saved CSV    → {csv_img}")
    print(f"[ErrorAnalysis] saved CSV    → {csv_cls}")

    return html_path
