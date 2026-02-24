"""
Central configuration for Week 2 – Lesion Segmentation pipeline.
All paths, hyper-parameters, and output directories live here.
"""

import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR    = Path("/Users/hanish9/Downloads/ACV_Case_Study")
DATA_DIR    = BASE_DIR / "data" / "archive"

# ISIC 2018 Task-1 segmentation data
ISIC_DIR    = DATA_DIR / "ISIC_Dataset"
TRAIN_IMGS  = ISIC_DIR / "ISIC2018_Task1-2_Training_Input"
TRAIN_MASKS = ISIC_DIR / "ISIC2018_Task1_Training_GroundTruth"
VAL_IMGS    = ISIC_DIR / "ISIC2018_Task1-2_Validation_Input"

# HAM10000 metadata for class labels
METADATA_CSV = DATA_DIR / "HAM10000_metadata.csv"

# Output root
OUT_DIR      = BASE_DIR / "week2_segmentation" / "outputs"
CKPT_DIR     = OUT_DIR / "checkpoints"
OVERLAY_DIR  = OUT_DIR / "overlays"
METRICS_DIR  = OUT_DIR / "metrics"
REPORTS_DIR  = OUT_DIR / "reports"
EMBED_DIR    = OUT_DIR / "embeddings"
GRADCAM_DIR  = OUT_DIR / "gradcam"

# ─── HAM10000 class info ───────────────────────────────────────────────────────

# Map HAM10000 dx codes to readable names
DX_LABELS = {
    "mel":   "Melanoma",
    "nv":    "Nevus",
    "bkl":   "Benign Keratosis",
    "bcc":   "Basal Cell Carcinoma",
    "akiec": "Actinic Keratosis",
    "df":    "Dermatofibroma",
    "vasc":  "Vascular Lesion",
}

# For class-wise analysis we group similar to requested categories
CLASS_GROUPS = {
    "Melanoma":          ["mel"],
    "Eczema-like":       ["bkl"],        # Benign keratosis – most eczema-like
    "Psoriasis-like":    ["akiec"],      # Actinic keratosis – scaling/patches
    "Acne-like":         ["nv"],         # Nevus – most numerous benign group
    "Other Malignant":   ["bcc"],
    "Other Benign":      ["df", "vasc"],
}

# ─── Dataset ──────────────────────────────────────────────────────────────────

IMG_SIZE    = (256, 256)   # (H, W) – resize target
TRAIN_SPLIT = 0.85         # fraction of training data used for training
SEED        = 42

# ─── Training ─────────────────────────────────────────────────────────────────

BATCH_SIZE  = 8
NUM_EPOCHS  = 30           # full run; notebook demo uses fewer
LR          = 1e-4
WEIGHT_DECAY = 1e-5

# ─── Augmentation ─────────────────────────────────────────────────────────────

# "base"       – spatial transforms only (no brightness)
# "brightness" – adds ColorJitter brightness augmentation
AUG_MODES = ["base", "brightness"]

BRIGHTNESS_FACTOR = 0.3    # ColorJitter brightness=(1-f, 1+f)

# ─── Architecture ─────────────────────────────────────────────────────────────

ARCHITECTURES = ["unet", "unetpp"]   # models to train

# Channel progression for encoder blocks
ENC_CHANNELS = [32, 64, 128, 256, 512]   # smaller than classic to save memory

# ─── Loss ─────────────────────────────────────────────────────────────────────

LOSS_FN = "combined"   # "dice" | "bce" | "combined"
BCE_WEIGHT = 0.5       # weight of BCE in combined loss (Dice gets 1-BCE_WEIGHT)

# ─── Evaluation ───────────────────────────────────────────────────────────────

THRESHOLD = 0.5        # sigmoid threshold for binary prediction

# ─── Embeddings ───────────────────────────────────────────────────────────────

EMBED_N_SAMPLES = 300  # number of GT masks to embed (t-SNE/UMAP)
TSNE_PERPLEXITY = 30
