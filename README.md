# Geometric Feature Learning for Dermoscopic Lesion Segmentation and Multi-Class Classification

A full Applied Computer Vision (ACV) course project implementing skin lesion analysis on the **HAM10000** and **ISIC 2018** datasets.

The repository covers two weeks of progressive work:

| Week | Topic | Dataset | Folder |
|------|-------|---------|--------|
| Week 1 | Multi-class skin lesion **classification** | HAM10000 | `ham10000/` |
| Week 2 | Lesion **segmentation** with U-Net & U-Net++ | ISIC 2018 Task 1 | `Segmentation/` |

---

## Repository Structure

```
ACV_Case_Study/
│
├── data/
│   └── archive/
│       ├── HAM10000_metadata.csv          ← class labels (dx codes)
│       ├── HAM10000_images_part_1/        ← not tracked (large)
│       ├── HAM10000_images_part_2/        ← not tracked (large)
│       └── ISIC_Dataset/
│           ├── ISIC2018_Task1-2_Training_Input/        ← not tracked (large)
│           ├── ISIC2018_Task1_Training_GroundTruth/    ← not tracked (large)
│           └── ISIC2018_Task1-2_Validation_Input/      ← not tracked (large)
│
├── ham10000/                   ← Week 1: Classification pipeline
│   ├── main.py
│   ├── src/
│   │   ├── dataset.py          ← HAM10000 dataset & class-balanced sampling
│   │   ├── model.py            ← ResNet18/50, EfficientNet-B3/B4 (transfer learning)
│   │   ├── train.py            ← training loop with early stopping
│   │   ├── evaluate.py         ← confusion matrix, per-class metrics
│   │   ├── gradcam.py          ← Grad-CAM saliency maps
│   │   └── utils.py            ← class weights, checkpointing
│   └── outputs/
│       ├── checkpoints/        ← saved model weights (.pth) — not tracked
│       ├── plots/              ← training curves — not tracked
│       └── reports/
│
├── Segmentation/               ← Week 2: Segmentation pipeline
│   ├── config.py               ← all paths & hyperparameters
│   ├── main.py                 ← CLI runner
│   ├── requirements.txt
│   ├── src/
│   │   ├── dataset.py          ← ISICSegDataset, brightness augmentation
│   │   ├── model.py            ← U-Net & U-Net++ (from scratch)
│   │   ├── losses.py           ← Dice Loss, BCE, Combined loss
│   │   ├── metrics.py          ← Dice, IoU, Precision, Recall, Specificity
│   │   ├── train.py            ← Trainer with ReduceLROnPlateau & checkpointing
│   │   ├── evaluate.py         ← per-image & class-wise evaluation
│   │   ├── visualize.py        ← overlay grids, training curves, bar charts
│   │   ├── gradcam.py          ← SegGradCAM on encoder layers
│   │   ├── embeddings.py       ← GT mask embeddings (flat + encoder) → t-SNE / UMAP
│   │   └── error_analysis.py   ← over-seg, boundary leakage, missed lesion + HTML report
│   ├── notebooks/
│   │   └── week2_segmentation.ipynb   ← full 11-section walkthrough
│   └── outputs/
│       ├── metrics/            ← CSV metric tables
│       ├── plots/              ← training curves, heatmaps
│       ├── reports/            ← HTML error reports, GT vs pred panels
│       ├── embeddings/         ← t-SNE / UMAP plots
│       └── gradcam/            ← Grad-CAM panels
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
└── README.md
```

---

## Week 1 — Multi-Class Skin Lesion Classification (HAM10000)

### Dataset
- **HAM10000** — 10,015 dermoscopy images across 7 diagnostic classes
- Labels from `HAM10000_metadata.csv` (`dx` column)

| Code | Diagnosis |
|------|-----------|
| `mel` | Melanoma |
| `nv` | Melanocytic Nevus |
| `bkl` | Benign Keratosis-like Lesion |
| `bcc` | Basal Cell Carcinoma |
| `akiec` | Actinic Keratosis / Intraepithelial Carcinoma |
| `df` | Dermatofibroma |
| `vasc` | Vascular Lesion |

### Models
Transfer-learning backbones with a custom classification head:
- **ResNet-18 / ResNet-50**
- **EfficientNet-B3 / EfficientNet-B4**

### Features
- Class-weighted `CrossEntropyLoss` to handle severe class imbalance
- Early stopping with best-checkpoint saving
- **Grad-CAM** visualisations on the last convolutional block
- Per-class precision, recall, F1 and confusion matrix

### Run

```bash
# From project root
python -m ham10000.main

# Custom options
python -m ham10000.main --epochs 20 --batch-size 32 --lr 1e-4 --patience 5
```

---

## Week 2 — Lesion Segmentation (ISIC 2018)

### Dataset
- **ISIC 2018 Task 1** — 2,594 training images with paired binary segmentation masks
- Images cross-referenced with HAM10000 metadata for diagnosis-level analysis

### Architectures

#### U-Net (Ronneberger et al., 2015)
Symmetric encoder–decoder with skip connections:
```
Input (3×256×256)
  └─ Encoder: 32→64→128→256→512 (MaxPool + DoubleConv blocks)
       └─ Bottleneck
            └─ Decoder: UpSample + Skip concat + DoubleConv (symmetric)
                 └─ Output (1×256×256) → Sigmoid
```

#### U-Net++ (Zhou et al., 2018)
Dense nested skip connections between every encoder–decoder node pair:
- Each intermediate node `x^{i,j}` aggregates encoder output at depth `i` plus **all** previous decoder nodes at the same depth
- Enables richer multi-scale feature fusion compared to standard U-Net

### Loss Functions

| Loss | Formula | Use case |
|------|---------|----------|
| **Dice Loss** | `1 - 2|P∩G| / (|P| + |G|)` | Class-imbalanced binary masks |
| **BCE** | `-[y·log p + (1-y)·log(1-p)]` | Stable gradient everywhere |
| **Combined** | `0.5·BCE + 0.5·Dice` | Best of both — used by default |

### Experiments

Two augmentation regimes compared:

| Experiment | Augmentations |
|---|---|
| `unet_base` | RandomHFlip + RandomVFlip + RandomRotation(±30°) |
| `unet_brightness` | Above + **ColorJitter brightness ±0.3** |

### Evaluation Metrics

| Metric | Formula |
|--------|---------|
| **Dice / F1** | `2·TP / (2·TP + FP + FN)` |
| **IoU (Jaccard)** | `TP / (TP + FP + FN)` |
| **Precision** | `TP / (TP + FP)` |
| **Recall** | `TP / (TP + FN)` |
| **Specificity** | `TN / (TN + FP)` |

### Error Analysis

Per-image errors are detected automatically:

| Error Type | Detection Rule |
|---|---|
| **Over-segmentation** | `pred_area / gt_area > 2.0` |
| **Boundary leakage** | `>25% of FP pixels lie outside a dilated GT region` |
| **Missed lesion** | `>30% of GT foreground not in prediction` |

An HTML report (`outputs/reports/*_error_report.html`) is generated with:
- Colour-coded error summary per class
- Per-image metrics table
- GT vs prediction comparison panels with Grad-CAM overlays

### Vector Embeddings of GT Masks

Ground-truth masks are embedded into a vector space to reveal morphological structure:

1. **Flat pixel embedding** — resize mask to 64×64, flatten to 4,096-D vector
2. **PCA** — reduce to 50 dimensions
3. **t-SNE** — project to 2D (clusters by lesion shape class)
4. **UMAP** *(optional, requires `umap-learn`)* — alternative 2D projection
5. **Encoder feature embedding** — global-average-pool the bottleneck feature map of the trained U-Net for each image, then project with t-SNE (captures both shape and texture)

### Run

```bash
cd Segmentation

# Quick demo (3 epochs, U-Net, base augmentation)
python main.py --epochs 3 --arch unet --aug base

# Full pipeline (30 epochs, both architectures, both aug modes)
python main.py --epochs 30 --arch both --aug both

# Skip training, use existing checkpoints
python main.py --skip-train
```

Or run the notebook:
```bash
jupyter notebook notebooks/week2_segmentation.ipynb
```

### Deliverables

| Output | Path |
|--------|------|
| Segmentation overlay images | `outputs/overlays/*.png` |
| Training curves | `outputs/plots/*_curves.png` |
| Metric comparison table | `outputs/metrics/experiment_comparison.csv` |
| Class-wise metrics heatmap | `outputs/plots/classwise_heatmap.png` |
| Dice distribution by class | `outputs/plots/dice_by_class_boxplot.png` |
| Error analysis HTML report | `outputs/reports/*_error_report.html` |
| GT vs Prediction comparison | `outputs/reports/*_gt_vs_pred_report.png` |
| Grad-CAM panels | `outputs/gradcam/*.png` |
| GT mask t-SNE embedding | `outputs/embeddings/gt_tsne.png` |
| Encoder feature t-SNE | `outputs/embeddings/*_encoder_tsne.png` |

---

## Setup

### Requirements
```bash
pip install torch torchvision numpy pandas opencv-python matplotlib scikit-learn Pillow
pip install umap-learn   # optional — for UMAP embeddings
```

Or use the segmentation requirements file:
```bash
pip install -r week2_segmentation/requirements.txt
```

### Data Setup
Download and place datasets at:
```
data/archive/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/
├── HAM10000_images_part_2/
└── ISIC_Dataset/
    ├── ISIC2018_Task1-2_Training_Input/
    ├── ISIC2018_Task1_Training_GroundTruth/
    └── ISIC2018_Task1-2_Validation_Input/
```

| Dataset | Source |
|---------|--------|
| HAM10000 | [Kaggle – skin-lesion-analysis-toward-melanoma-detection](https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection) |
| ISIC 2018 Task 1 | [ISIC Challenge 2018](https://challenge.isic-archive.com/data/#2018) |

---

## References

- Ronneberger, O., Fischer, P., & Brox, T. (2015). **U-Net: Convolutional Networks for Biomedical Image Segmentation**. MICCAI. https://arxiv.org/abs/1505.04597
- Zhou, Z. et al. (2018). **UNet++: A Nested U-Net Architecture for Medical Image Segmentation**. DLMIA. https://arxiv.org/abs/1807.10165
- Selvaraju, R.R. et al. (2017). **Grad-CAM: Visual Explanations from Deep Networks**. ICCV. https://arxiv.org/abs/1610.02391
- Tschandl, P. et al. (2018). **The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions**. Scientific Data.
- Codella, N. et al. (2018). **Skin Lesion Analysis Toward Melanoma Detection: ISIC 2018 Challenge**. https://arxiv.org/abs/1902.03368
