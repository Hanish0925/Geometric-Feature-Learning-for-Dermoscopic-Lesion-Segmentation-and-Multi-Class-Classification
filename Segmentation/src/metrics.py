"""
Segmentation evaluation metrics.

All functions operate on torch.Tensor or numpy.ndarray in {0, 1}.

Functions
---------
dice_score(pred, gt)        → float
iou_score(pred, gt)         → float
precision_score(pred, gt)   → float
recall_score(pred, gt)      → float
compute_all(pred, gt)       → dict
batch_metrics(preds, gts)   → dict of lists
"""

import numpy as np
import torch


EPS = 1e-7


def _to_np(x) -> np.ndarray:
    """Accept torch.Tensor or ndarray, return float32 ndarray."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _binarise(pred: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (pred >= threshold).astype(np.float32)


# ─── Per-image metrics ────────────────────────────────────────────────────────


def dice_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """
    Dice / F1 = 2·|P∩G| / (|P| + |G|)
    pred can be probability map or binary; gt must be binary {0,1}.
    """
    pred = _binarise(_to_np(pred).ravel(), threshold)
    gt   = _to_np(gt).ravel()
    intersection = (pred * gt).sum()
    return float((2.0 * intersection + EPS) / (pred.sum() + gt.sum() + EPS))


def iou_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Intersection over Union (Jaccard index)."""
    pred = _binarise(_to_np(pred).ravel(), threshold)
    gt   = _to_np(gt).ravel()
    intersection = (pred * gt).sum()
    union = pred.sum() + gt.sum() - intersection
    return float((intersection + EPS) / (union + EPS))


def precision_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Precision = TP / (TP + FP)"""
    pred = _binarise(_to_np(pred).ravel(), threshold)
    gt   = _to_np(gt).ravel()
    tp = (pred * gt).sum()
    return float((tp + EPS) / (pred.sum() + EPS))


def recall_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Recall / Sensitivity = TP / (TP + FN)"""
    pred = _binarise(_to_np(pred).ravel(), threshold)
    gt   = _to_np(gt).ravel()
    tp = (pred * gt).sum()
    return float((tp + EPS) / (gt.sum() + EPS))


def specificity_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Specificity = TN / (TN + FP)"""
    pred = _binarise(_to_np(pred).ravel(), threshold)
    gt   = _to_np(gt).ravel()
    tn = ((1 - pred) * (1 - gt)).sum()
    fp = (pred * (1 - gt)).sum()
    return float((tn + EPS) / (tn + fp + EPS))


def compute_all(
    pred,
    gt,
    threshold: float = 0.5,
) -> dict:
    """Compute Dice, IoU, Precision, Recall, Specificity for one sample."""
    return {
        "dice":        dice_score(pred, gt, threshold),
        "iou":         iou_score(pred, gt, threshold),
        "precision":   precision_score(pred, gt, threshold),
        "recall":      recall_score(pred, gt, threshold),
        "specificity": specificity_score(pred, gt, threshold),
    }


# ─── Batch / dataset ──────────────────────────────────────────────────────────


def batch_metrics(
    preds,     # (B, 1, H, W) logits or probs or binary
    gts,       # (B, 1, H, W) binary gt
    threshold: float = 0.5,
    apply_sigmoid: bool = True,
) -> dict:
    """
    Compute metrics per image in a batch.

    Returns
    -------
    dict of lists, keys: "dice", "iou", "precision", "recall", "specificity"
    """
    if apply_sigmoid and isinstance(preds, torch.Tensor):
        preds = torch.sigmoid(preds)

    preds_np = _to_np(preds)
    gts_np   = _to_np(gts)

    results: dict = {k: [] for k in ["dice", "iou", "precision", "recall", "specificity"]}

    for p, g in zip(preds_np, gts_np):
        m = compute_all(p, g, threshold)
        for k, v in m.items():
            results[k].append(v)

    return results


def mean_metrics(metrics_dict: dict) -> dict:
    """Return mean of each metric list."""
    return {k: float(np.mean(v)) for k, v in metrics_dict.items()}
