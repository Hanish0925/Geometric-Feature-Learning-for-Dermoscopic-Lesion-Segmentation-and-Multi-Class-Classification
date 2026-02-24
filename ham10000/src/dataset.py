"""
HAM10000 dataset: loading, splitting, transforms, and DataLoaders.

Images live across two directories; this module merges them transparently.
Stratified splits preserve class ratios across train / val / test.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# -------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------

CLASS_NAMES: List[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}

# ImageNet statistics used for ResNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

INPUT_SIZE = 224


# -------------------------------------------------------------------
# Transform factories
# -------------------------------------------------------------------

def get_train_transforms(augment: bool = False) -> transforms.Compose:
    """
    Training transforms.

    augment=False : baseline (resize + normalize only)
    augment=True  : dermoscopy-appropriate augmentations added

    Augmentation rationale for skin lesions:
      - Flips/rotation : lesions have no canonical orientation
      - ColorJitter    : moderate — preserves diagnostically relevant colors
      - RandomResizedCrop: slight zoom variation, never crops below 80% of image
    What is intentionally excluded:
      - Grayscale      : color asymmetry is a key diagnostic feature
      - RandomErasing  : could erase the lesion itself
      - Aggressive hue : would shift melanin pigmentation unrealistically
    """
    if not augment:
        return transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    return transforms.Compose([
        transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms() -> transforms.Compose:
    """Deterministic transforms for validation and test — never augmented."""
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# -------------------------------------------------------------------
# Image path resolver
# -------------------------------------------------------------------

def build_image_lookup(image_dirs: List[str]) -> Dict[str, str]:
    """
    Scan *image_dirs* and return a dict mapping image_id -> absolute path.
    Supports .jpg / .jpeg / .png extensions.
    """
    lookup: Dict[str, str] = {}
    for directory in image_dirs:
        for fname in os.listdir(directory):
            stem = Path(fname).stem          # e.g. "ISIC_0024306"
            lookup[stem] = os.path.join(directory, fname)
    return lookup


# -------------------------------------------------------------------
# PyTorch Dataset
# -------------------------------------------------------------------

class HAM10000Dataset(Dataset):
    """
    PyTorch Dataset for HAM10000 dermoscopic images.

    Parameters
    ----------
    df : pd.DataFrame
        Subset of the metadata dataframe (already split).
    image_lookup : dict
        Mapping from image_id -> full file path.
    transform : callable, optional
        torchvision transform pipeline.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_lookup: Dict[str, str],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_lookup = image_lookup
        self.transform = transform

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.df)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        image_id: str = row["image_id"]
        label: int = CLASS_TO_IDX[row["dx"]]

        path = self.image_lookup.get(image_id)
        if path is None:
            raise FileNotFoundError(
                f"image_id '{image_id}' not found in any image directory."
            )

        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, label

    # ------------------------------------------------------------------
    @property
    def labels(self) -> np.ndarray:
        """Integer labels array — useful for computing class weights."""
        return self.df["dx"].map(CLASS_TO_IDX).values


# -------------------------------------------------------------------
# Split + DataLoader factory
# -------------------------------------------------------------------

def load_and_split_metadata(
    csv_path: str,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load metadata CSV and perform a **two-step stratified split**.

    Step 1: split off the test set  (remaining = train_ratio + val_ratio)
    Step 2: split the remainder into train and val

    Returns
    -------
    train_df, val_df, test_df
    """
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["dx"])

    test_ratio = 1.0 - train_ratio - val_ratio
    # val_ratio relative to the non-test portion
    val_ratio_relative = val_ratio / (train_ratio + val_ratio)

    train_val_df, test_df = train_test_split(
        df, test_size=test_ratio, stratify=df["dx"], random_state=seed
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_relative,
        stratify=train_val_df["dx"],
        random_state=seed,
    )

    # sanity print
    total = len(df)
    print(
        f"Split sizes — train: {len(train_df)} ({len(train_df)/total:.1%})  "
        f"val: {len(val_df)} ({len(val_df)/total:.1%})  "
        f"test: {len(test_df)} ({len(test_df)/total:.1%})"
    )
    return train_df, val_df, test_df


def create_dataloaders(
    csv_path: str,
    image_dirs: List[str],
    batch_size: int = 32,
    num_workers: int = 4,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
    seed: int = 42,
    augment: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray]:
    """
    End-to-end factory: CSV + image dirs -> three DataLoaders + label array
    for class-weight computation.

    Parameters
    ----------
    augment : bool
        If True, applies dermoscopy augmentations to the training set only.

    Returns
    -------
    train_loader, val_loader, test_loader, train_labels (np.ndarray)
    """
    train_df, val_df, test_df = load_and_split_metadata(
        csv_path, train_ratio, val_ratio, seed
    )
    image_lookup = build_image_lookup(image_dirs)

    print(f"Augmentation: {'enabled' if augment else 'disabled (baseline)'}")

    train_ds = HAM10000Dataset(train_df, image_lookup, transform=get_train_transforms(augment))
    val_ds   = HAM10000Dataset(val_df,   image_lookup, transform=get_val_transforms())
    test_ds  = HAM10000Dataset(test_df,  image_lookup, transform=get_val_transforms())

    # pin_memory=False: MPS does not support pinned memory (avoids UserWarning)
    loader_kwargs = dict(num_workers=num_workers, pin_memory=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, train_ds.labels
