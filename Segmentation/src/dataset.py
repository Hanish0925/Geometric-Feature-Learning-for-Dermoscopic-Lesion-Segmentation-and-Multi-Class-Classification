"""
ISIC 2018 Segmentation Dataset with optional brightness augmentation.

Classes
-------
ISICSegDataset  – PyTorch Dataset for image + binary mask pairs.

Helpers
-------
get_loaders(aug_mode)  – Returns (train_loader, val_loader, class_map).
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ──────────────────────────────────────────────────────────────────────────────


def _build_transform(img_size: Tuple[int, int], aug_mode: str):
    """
    Return (img_transform, mask_transform) callables.

    aug_mode == "base"       : RandomHFlip + RandomVFlip + RandomRotation
    aug_mode == "brightness" : above + ColorJitter brightness
    """
    from torchvision.transforms import functional as TF

    class PairedTransform:
        """Applies identical spatial transforms to image AND mask."""

        def __init__(self, aug_mode: str, img_size: Tuple[int, int]):
            self.img_size = img_size
            self.aug_mode = aug_mode

            if aug_mode == "brightness":
                self.color_jitter = transforms.ColorJitter(brightness=0.3)
            else:
                self.color_jitter = None

        def __call__(self, img: torch.Tensor, mask: torch.Tensor):
            # Resize
            img  = TF.resize(img,  list(self.img_size))
            mask = TF.resize(mask, list(self.img_size),
                             interpolation=transforms.InterpolationMode.NEAREST)

            # Random horizontal flip
            if random.random() > 0.5:
                img  = TF.hflip(img)
                mask = TF.hflip(mask)

            # Random vertical flip
            if random.random() > 0.5:
                img  = TF.vflip(img)
                mask = TF.vflip(mask)

            # Random rotation ±30°
            angle = random.uniform(-30, 30)
            img  = TF.rotate(img,  angle)
            mask = TF.rotate(mask, angle,
                             interpolation=transforms.InterpolationMode.NEAREST)

            # Brightness (image only)
            if self.color_jitter is not None:
                img = self.color_jitter(img)

            return img, mask

    return PairedTransform(aug_mode, img_size)


class ISICSegDataset(Dataset):
    """
    Parameters
    ----------
    img_paths   : list of Path/str to JPEG images
    mask_paths  : list of Path/str to PNG binary masks (same order)
    img_size    : (H, W) resize target
    augment     : PairedTransform or None
    label_map   : dict {image_id_stem: dx_code}  (optional, for class filtering)
    """

    # ImageNet normalisation (images are RGB)
    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]

    def __init__(
        self,
        img_paths:  List[Path],
        mask_paths: List[Path],
        img_size:   Tuple[int, int] = (256, 256),
        augment=None,
        label_map:  Optional[Dict[str, str]] = None,
    ):
        assert len(img_paths) == len(mask_paths), (
            f"Image/mask count mismatch: {len(img_paths)} vs {len(mask_paths)}"
        )
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.img_size   = img_size
        self.augment    = augment
        self.label_map  = label_map or {}

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])
        self.mask_to_tensor = transforms.ToTensor()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _load_img(self, path: Path) -> torch.Tensor:
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
        return self.to_tensor(img)

    def _load_mask(self, path: Path) -> torch.Tensor:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size[1], self.img_size[0]),
                          interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)
        return torch.from_numpy(mask).unsqueeze(0)   # (1, H, W)

    # ── interface ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path  = Path(self.img_paths[idx])
        mask_path = Path(self.mask_paths[idx])

        img  = self._load_img(img_path)
        mask = self._load_mask(mask_path)

        if self.augment is not None:
            img, mask = self.augment(img, mask)

        stem  = img_path.stem                    # e.g. "ISIC_0000000"
        label = self.label_map.get(stem, "unknown")

        return img, mask, stem, label


# ──────────────────────────────────────────────────────────────────────────────
# Loader factory
# ──────────────────────────────────────────────────────────────────────────────


def _build_label_map(metadata_csv: Path) -> Dict[str, str]:
    """Return {ISIC_XXXXXXX: dx_code} from HAM10000 metadata."""
    if not metadata_csv.exists():
        return {}
    df = pd.read_csv(metadata_csv)
    return dict(zip(df["image_id"].astype(str), df["dx"].astype(str)))


def get_loaders(
    train_imgs:   Path,
    train_masks:  Path,
    metadata_csv: Path,
    img_size:     Tuple[int, int] = (256, 256),
    batch_size:   int  = 8,
    train_split:  float = 0.85,
    aug_mode:     str   = "base",
    seed:         int   = 42,
    num_workers:  int   = 0,
) -> Tuple[DataLoader, DataLoader, Dict[str, str]]:
    """
    Build train + validation DataLoaders.

    Returns
    -------
    train_loader, val_loader, label_map
    """
    random.seed(seed)
    np.random.seed(seed)

    # Collect matched pairs
    img_files  = sorted(train_imgs.glob("*.jpg"))
    mask_files = sorted(train_masks.glob("*.png"))

    # Build lookup by stem ISIC_XXXXXXX → mask path
    mask_lookup: Dict[str, Path] = {
        p.stem.replace("_segmentation", ""): p for p in mask_files
    }

    paired_imgs: List[Path]  = []
    paired_masks: List[Path] = []
    for ip in img_files:
        stem = ip.stem
        if stem in mask_lookup:
            paired_imgs.append(ip)
            paired_masks.append(mask_lookup[stem])

    n = len(paired_imgs)
    idx = list(range(n))
    random.shuffle(idx)
    split = int(n * train_split)
    train_idx = idx[:split]
    val_idx   = idx[split:]

    label_map = _build_label_map(metadata_csv)

    aug = _build_transform(img_size, aug_mode)

    train_ds = ISICSegDataset(
        [paired_imgs[i]  for i in train_idx],
        [paired_masks[i] for i in train_idx],
        img_size=img_size,
        augment=aug,
        label_map=label_map,
    )
    val_ds = ISICSegDataset(
        [paired_imgs[i]  for i in val_idx],
        [paired_masks[i] for i in val_idx],
        img_size=img_size,
        augment=None,          # no augmentation on validation
        label_map=label_map,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"[Dataset] aug_mode='{aug_mode}'  "
          f"train={len(train_ds)}  val={len(val_ds)}")

    return train_loader, val_loader, label_map
