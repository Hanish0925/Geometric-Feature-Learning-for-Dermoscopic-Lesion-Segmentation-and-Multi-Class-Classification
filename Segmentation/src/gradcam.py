"""
Gradient-weighted Class Activation Maps (Grad-CAM) for segmentation models.

For segmentation we define the "score" as the mean predicted probability over
the foreground (lesion) pixels — this gives a meaningful gradient signal that
highlights which encoder features most contributed to detecting the lesion.

Classes
-------
SegGradCAM   – computes Grad-CAM for U-Net / U-Net++ encoder layers
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .visualize import tensor_to_rgb


class SegGradCAM:
    """
    Grad-CAM for a segmentation model targeting an encoder feature layer.

    Usage
    -----
    gcam = SegGradCAM(model, target_layer=model.encoder[-1])
    cam  = gcam.compute(img_tensor)          # (H, W) heatmap in [0,1]
    gcam.visualise_and_save(img, gt, pred, cam, path)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer

        self._fmap:  Optional[torch.Tensor] = None
        self._grad:  Optional[torch.Tensor] = None

        self._handles = [
            target_layer.register_forward_hook(self._save_fmap),
            target_layer.register_full_backward_hook(self._save_grad),
        ]

    # ── hooks ────────────────────────────────────────────────────────────────

    def _save_fmap(self, module, input, output):
        self._fmap = output.detach()

    def _save_grad(self, module, grad_input, grad_output):
        self._grad = grad_output[0].detach()

    def remove_hooks(self):
        for h in self._handles:
            h.remove()

    # ── core ─────────────────────────────────────────────────────────────────

    def compute(
        self,
        img_tensor: torch.Tensor,    # (1, 3, H, W) normalised
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Returns
        -------
        cam : np.ndarray  (H, W) float32 in [0, 1]  — upsampled to input size
        """
        self.model.eval()
        img_tensor = img_tensor.to(device).requires_grad_(False)

        # Forward pass (keep graph for backward)
        with torch.set_grad_enabled(True):
            img_t = img_tensor.clone().detach().requires_grad_(True)
            logits = self.model(img_t)                    # (1, 1, H, W)
            probs  = torch.sigmoid(logits)

            # Score = mean probability of predicted lesion pixels
            score = probs.mean()
            self.model.zero_grad()
            score.backward()

        # Grad-CAM weights: global average pooling of gradients
        weights = self._grad.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self._fmap).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Upsample to input resolution
        H, W = img_tensor.shape[2], img_tensor.shape[3]
        cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam.astype(np.float32)

    # ── visualisation ────────────────────────────────────────────────────────

    def visualise_and_save(
        self,
        img_tensor: torch.Tensor,     # (1, 3, H, W)
        gt_mask:    np.ndarray,       # (H, W) or (1, H, W) binary
        pred_mask:  np.ndarray,       # (H, W) or (1, H, W) binary
        cam:        np.ndarray,       # (H, W) in [0, 1]
        save_path:  Path,
        image_id:   str = "",
        dx_label:   str = "",
    ) -> None:
        """
        Save a panel:
        [Original | GT Overlay | Pred Overlay | Grad-CAM | Grad-CAM + Pred]
        """
        img_rgb = tensor_to_rgb(img_tensor.squeeze(0))
        H, W    = img_rgb.shape[:2]

        if gt_mask.ndim == 3:
            gt_mask = gt_mask[0]
        if pred_mask.ndim == 3:
            pred_mask = pred_mask[0]

        gt_bin   = (gt_mask > 0.5).astype(np.uint8)
        pred_bin = (pred_mask > 0.5).astype(np.uint8)

        # Colour-mapped CAM (jet)
        cam_u8      = (cam * 255).astype(np.uint8)
        cam_colored = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
        cam_colored = cv2.cvtColor(cam_colored, cv2.COLOR_BGR2RGB)

        # CAM blended with original image
        cam_blend = cv2.addWeighted(img_rgb, 0.5, cam_colored, 0.5, 0)

        # GT contour overlay
        gt_ov = img_rgb.copy()
        cnts, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cv2.cvtColor(gt_ov, cv2.COLOR_RGB2BGR), cnts, -1, (0, 255, 0), 2)
        gt_ov_bgr = cv2.cvtColor(gt_ov, cv2.COLOR_RGB2BGR)
        cv2.drawContours(gt_ov_bgr, cnts, -1, (0, 255, 0), 2)
        gt_ov = cv2.cvtColor(gt_ov_bgr, cv2.COLOR_BGR2RGB)

        # Pred contour overlay
        pred_ov = img_rgb.copy()
        cnts2, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pred_ov_bgr = cv2.cvtColor(pred_ov, cv2.COLOR_RGB2BGR)
        cv2.drawContours(pred_ov_bgr, cnts2, -1, (0, 165, 255), 2)
        pred_ov = cv2.cvtColor(pred_ov_bgr, cv2.COLOR_BGR2RGB)

        # Error map
        error = np.zeros((H, W, 3), dtype=np.uint8)
        error[(pred_bin == 1) & (gt_bin == 1)] = [0, 200, 0]    # TP green
        error[(pred_bin == 1) & (gt_bin == 0)] = [255, 0, 0]    # FP red
        error[(pred_bin == 0) & (gt_bin == 1)] = [0, 0, 255]    # FN blue

        panels = [img_rgb, gt_ov, pred_ov, cam_colored, cam_blend, error]
        labels = ["Original", "GT Contour", "Pred Contour",
                  "Grad-CAM", "CAM + Image", "Error Map\n(G=TP R=FP B=FN)"]

        fig, axes = plt.subplots(1, 6, figsize=(22, 4))
        title = f"{image_id}  {dx_label}" if dx_label else image_id
        fig.suptitle(title, fontsize=10, fontweight="bold")

        for ax, panel, lbl in zip(axes, panels, labels):
            ax.imshow(panel)
            ax.set_title(lbl, fontsize=9)
            ax.axis("off")

        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()


# ─── batch helper ─────────────────────────────────────────────────────────────


def run_gradcam_batch(
    model:      nn.Module,
    target_layer: nn.Module,
    images:     torch.Tensor,     # (B, 3, H, W)
    gt_masks:   torch.Tensor,     # (B, 1, H, W)
    pred_masks: np.ndarray,       # (B, 1, H, W) binary
    image_ids:  List[str],
    dx_labels:  List[str],
    save_dir:   Path,
    device:     str = "cpu",
    max_samples: int = 20,
) -> None:
    """Compute and save Grad-CAM panels for up to max_samples images."""
    gcam = SegGradCAM(model, target_layer)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    n = min(max_samples, images.shape[0])
    print(f"[GradCAM] Generating {n} Grad-CAM panels …")

    for i in range(n):
        img_t  = images[i:i+1].to(device)
        cam    = gcam.compute(img_t, device=device)
        gt_np  = gt_masks[i].cpu().numpy()
        pred_np = pred_masks[i]

        gcam.visualise_and_save(
            img_tensor = img_t,
            gt_mask    = gt_np,
            pred_mask  = pred_np,
            cam        = cam,
            save_path  = save_dir / f"{image_ids[i]}_gradcam.png",
            image_id   = image_ids[i],
            dx_label   = dx_labels[i],
        )

    gcam.remove_hooks()
    print(f"[GradCAM] Done. Panels saved to {save_dir}")
