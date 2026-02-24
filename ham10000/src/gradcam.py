"""
Grad-CAM segmentation overlays for HAM10000.

Generates class-activation heatmaps overlaid on dermoscopic images.
Works with ResNet and EfficientNet backbones.

The computation is always run on CPU to avoid MPS gradient-hook limitations
with PyTorch's MPS backend.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

from .dataset import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE


# ---------------------------------------------------------------------------
# Grad-CAM core
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Grad-CAM (Selvaraju et al., 2017) localisation heatmap.

    Parameters
    ----------
    model : nn.Module
        The classifier (moved to CPU internally for grad-hook safety).
    target_layer : nn.Module
        The convolutional layer whose activations are visualised.
        Must be a submodule of *model*.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        # Run everything on CPU — avoids MPS backward hook limitations
        self._model = model.cpu().eval()
        self._activations: Optional[torch.Tensor] = None
        self._gradients:   Optional[torch.Tensor] = None

        self._hooks = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    # ------------------------------------------------------------------
    def _save_activations(self, module, inp, output) -> None:
        self._activations = output.detach()

    def _save_gradients(self, module, grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    # ------------------------------------------------------------------
    def compute(
        self,
        img_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Compute Grad-CAM heatmap for one image.

        Parameters
        ----------
        img_tensor : torch.Tensor, shape (1, 3, H, W)
            Normalised image tensor (will be moved to CPU).
        class_idx : int, optional
            Target class index. If None, uses the predicted class.

        Returns
        -------
        cam : np.ndarray, shape (H, W), values in [0, 1]
        class_idx : int
        """
        x = img_tensor.cpu().float()
        x.requires_grad_(True)

        self._model.zero_grad()
        logits = self._model(x)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward()

        grad = self._gradients[0].float()   # (C, H, W)
        act  = self._activations[0].float() # (C, H, W)

        weights = grad.mean(dim=(1, 2))                     # (C,)
        cam = torch.relu((weights[:, None, None] * act).sum(0))  # (H, W)
        cam = cam.numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx

    # ------------------------------------------------------------------
    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------

def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Denormalise an ImageNet-normalised tensor and return a PIL RGB image.
    tensor: (3, H, W)
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.cpu().float() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((img * 255).astype(np.uint8))


def make_overlay(
    original_pil: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> Image.Image:
    """
    Blend a Grad-CAM heatmap onto the original image.

    Parameters
    ----------
    original_pil : PIL.Image  (RGB, any size)
    cam          : np.ndarray (H, W), values in [0, 1]
    alpha        : heatmap opacity
    colormap     : matplotlib colormap name

    Returns
    -------
    PIL.Image  (RGB)
    """
    orig = original_pil.resize((INPUT_SIZE, INPUT_SIZE))
    orig_arr = np.array(orig).astype(float) / 255.0

    # Upsample cam to INPUT_SIZE × INPUT_SIZE
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (INPUT_SIZE, INPUT_SIZE), Image.BILINEAR
        )
    ).astype(float) / 255.0

    cmap = plt.get_cmap(colormap)
    heat = cmap(cam_resized)[..., :3]  # (H, W, 3) RGB

    blended = (1 - alpha) * orig_arr + alpha * heat
    blended = (blended.clip(0, 1) * 255).astype(np.uint8)
    return Image.fromarray(blended)


# ---------------------------------------------------------------------------
# Batch overlay generator
# ---------------------------------------------------------------------------

def generate_overlays(
    gradcam: GradCAM,
    image_paths: List[str],
    tensor_inputs: List[torch.Tensor],
    true_labels: List[int],
    pred_labels: List[int],
    class_names: List[str],
    output_dir: str,
    run_label: str = "",
) -> None:
    """
    For each (image_path, tensor, true_label, pred_label), produce one overlay
    figure saved to *output_dir*.

    The figure contains 3 panels: Original | Grad-CAM | Overlay.
    Files are named: {true_class}_pred{pred_class}_{idx:03d}.png
    """
    os.makedirs(output_dir, exist_ok=True)
    title_prefix = f"[{run_label}] " if run_label else ""

    for idx, (path, tensor, true, pred) in enumerate(
        zip(image_paths, tensor_inputs, true_labels, pred_labels)
    ):
        orig_pil = Image.open(path).convert("RGB")
        cam, _ = gradcam.compute(tensor.unsqueeze(0), class_idx=pred)
        overlay_pil = make_overlay(orig_pil, cam)

        orig_resized = orig_pil.resize((INPUT_SIZE, INPUT_SIZE))

        # Heatmap-only panel
        cmap = plt.get_cmap("jet")
        cam_up = np.array(
            Image.fromarray((cam * 255).astype(np.uint8)).resize(
                (INPUT_SIZE, INPUT_SIZE), Image.BILINEAR
            )
        ).astype(float) / 255.0
        heat_arr = (cmap(cam_up)[..., :3] * 255).astype(np.uint8)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(orig_resized);  axes[0].set_title("Original");  axes[0].axis("off")
        axes[1].imshow(heat_arr);      axes[1].set_title("Grad-CAM");  axes[1].axis("off")
        axes[2].imshow(overlay_pil);   axes[2].set_title("Overlay");   axes[2].axis("off")

        true_name = class_names[true]
        pred_name = class_names[pred]
        correct   = "✓" if true == pred else "✗"
        fig.suptitle(
            f"{title_prefix}True: {true_name}  |  Pred: {pred_name}  {correct}",
            fontsize=11,
        )
        plt.tight_layout()

        fname = f"{true_name}_pred{pred_name}_{idx:03d}.png"
        fig.savefig(os.path.join(output_dir, fname), dpi=120, bbox_inches="tight")
        plt.close(fig)

    print(f"  Overlays saved ({len(image_paths)} images) → {output_dir}")
