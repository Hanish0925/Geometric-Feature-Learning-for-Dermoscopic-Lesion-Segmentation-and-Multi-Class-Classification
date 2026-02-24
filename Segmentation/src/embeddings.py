"""
Vector Embeddings of Ground-Truth Segmentation Masks.

Two embedding strategies:
  1. Raw pixel flattening + PCA  (fast, interpretable)
  2. Encoder-feature embeddings  (semantic, from trained U-Net encoder)

Both are visualised with t-SNE and optionally UMAP.

Functions
---------
flat_embeddings(mask_paths, img_size)
    → np.ndarray (N, H*W) from raw binary masks

encoder_embeddings(model, loader, device)
    → np.ndarray (N, D) from encoder bottleneck features

tsne_plot(embeddings, labels, save_path, title)
umap_plot(embeddings, labels, save_path, title)   # requires umap-learn
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ─── Raw mask embeddings ──────────────────────────────────────────────────────


def flat_embeddings(
    mask_paths: List[Path],
    img_size:   Tuple[int, int] = (64, 64),   # down-sample before flattening
) -> np.ndarray:
    """
    Flatten each binary mask into a 1-D vector after resizing to img_size.

    Returns
    -------
    X : np.ndarray  shape (N, H*W)  dtype float32  values {0, 1}
    """
    vecs = []
    for p in mask_paths:
        mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (img_size[1], img_size[0]),
                          interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)
        vecs.append(mask.ravel())
    return np.stack(vecs, axis=0)


# ─── Encoder feature embeddings ───────────────────────────────────────────────


@torch.no_grad()
def encoder_embeddings(
    model:   nn.Module,
    loader,
    device:  str = "cpu",
    layer:   int = -1,   # which encoder feature to use (-1 = deepest / bottleneck)
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Extract encoder feature embeddings from the trained model.

    Supports UNet and UNetPlusPlus (both expose .encoder_features()).

    Parameters
    ----------
    layer : encoder level to pool (default -1 → deepest = bottleneck).

    Returns
    -------
    embeddings : (N, D)  global-average-pooled encoder feature vectors
    image_ids  : list of image stem strings
    labels     : list of dx labels
    """
    model.eval()
    model.to(device)

    all_feats: List[np.ndarray] = []
    all_ids:   List[str]        = []
    all_labels:List[str]        = []

    for batch in loader:
        imgs, masks, stems, lbls = batch
        imgs = imgs.to(device)

        feats_list = model.encoder_features(imgs)
        feat = feats_list[layer]              # (B, C, h, w)
        # Global average pool → (B, C)
        pooled = feat.mean(dim=(2, 3)).cpu().numpy()

        all_feats.append(pooled)
        all_ids.extend(list(stems))
        all_labels.extend(list(lbls))

    embeddings = np.concatenate(all_feats, axis=0)   # (N, C)
    return embeddings, all_ids, all_labels


# ─── Dimensionality reduction ─────────────────────────────────────────────────


def reduce_pca(X: np.ndarray, n_components: int = 50) -> np.ndarray:
    """PCA reduction before t-SNE (standard practice for stability)."""
    n_comp = min(n_components, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=42)
    return pca.fit_transform(X)


from sklearn.manifold import TSNE
import numpy as np

def reduce_tsne(
    X: np.ndarray,
    perplexity: int = 30,
    max_iter: int = 1000,
) -> np.ndarray:
    """t-SNE to 2-D (sklearn >= 1.4 compatible)."""

    # Optional PCA pre-reduction
    if X.shape[1] > 50:
        X = reduce_pca(X, n_components=50)

    n_samples = X.shape[0]

    # Safety: perplexity must be < n_samples
    if perplexity >= n_samples:
        perplexity = max(5, n_samples // 3)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=max_iter,      # ✅ FIXED (was n_iter)
        random_state=42,
        init="pca",
        learning_rate="auto"
    )

    return tsne.fit_transform(X)


def reduce_umap(X: np.ndarray, n_neighbors: int = 15) -> Optional[np.ndarray]:
    """UMAP to 2-D (optional – requires umap-learn)."""
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1,
                            random_state=42)
        return reducer.fit_transform(X)
    except ImportError:
        print("[Embeddings] umap-learn not installed. Skipping UMAP.")
        return None


# ─── Plot helpers ─────────────────────────────────────────────────────────────


_LABEL_COLORS = {
    "mel":   "#e41a1c",
    "nv":    "#377eb8",
    "bkl":   "#4daf4a",
    "bcc":   "#984ea3",
    "akiec": "#ff7f00",
    "df":    "#a65628",
    "vasc":  "#f781bf",
    "unknown": "#999999",
}


def _scatter_2d(
    coords:    np.ndarray,   # (N, 2)
    labels:    List[str],
    title:     str,
    save_path: Path,
    method:    str = "t-SNE",
) -> None:
    unique = sorted(set(labels))
    fig, ax = plt.subplots(figsize=(10, 8))

    for lbl in unique:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        color = _LABEL_COLORS.get(lbl, "#888888")
        ax.scatter(
            coords[idx, 0], coords[idx, 1],
            c=color, label=lbl, s=15, alpha=0.7, edgecolors="none",
        )

    ax.set_title(f"{title}  ({method})", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"{method}-1")
    ax.set_ylabel(f"{method}-2")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=2)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[Embeddings] saved {method} plot → {save_path}")


def tsne_plot(
    embeddings: np.ndarray,
    labels:     List[str],
    save_path:  Path,
    title:      str = "GT Mask Embeddings",
    perplexity: int = 30,
) -> np.ndarray:
    """Compute t-SNE and save scatter plot. Returns 2-D coords."""
    coords = reduce_tsne(embeddings, perplexity=perplexity)
    _scatter_2d(coords, labels, title, save_path, method="t-SNE")
    return coords


def umap_plot(
    embeddings: np.ndarray,
    labels:     List[str],
    save_path:  Path,
    title:      str = "GT Mask Embeddings",
) -> Optional[np.ndarray]:
    """Compute UMAP and save scatter plot. Returns 2-D coords or None."""
    coords = reduce_umap(embeddings)
    if coords is not None:
        _scatter_2d(coords, labels, title, save_path, method="UMAP")
    return coords


# ─── GT mask embedding pipeline ───────────────────────────────────────────────


def run_gt_embedding_pipeline(
    mask_paths:  List[Path],
    labels:      List[str],
    save_dir:    Path,
    img_size:    Tuple[int, int] = (64, 64),
    n_samples:   int  = 300,
    perplexity:  int  = 30,
) -> dict:
    """
    End-to-end pipeline:
      1. Load binary GT masks as flat vectors
      2. PCA → 50 dims
      3. t-SNE → 2-D
      4. (Optional) UMAP → 2-D
      5. Save scatter plots and return embedding arrays

    Returns dict with keys: "flat", "pca", "tsne", "umap" (if available)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Subsample
    n = min(n_samples, len(mask_paths))
    idx = np.random.choice(len(mask_paths), n, replace=False)
    sel_paths  = [mask_paths[i]  for i in idx]
    sel_labels = [labels[i]      for i in idx]

    print(f"[Embeddings] Building flat GT embeddings for {n} masks …")
    flat = flat_embeddings(sel_paths, img_size=img_size)    # (N, 64*64)

    print(f"[Embeddings] PCA ({flat.shape[1]}D → 50D) …")
    pca = reduce_pca(flat, n_components=50)

    print("[Embeddings] t-SNE (50D → 2D) …")
    tsne_coords = tsne_plot(
        pca, sel_labels,
        save_path = save_dir / "gt_tsne.png",
        title     = "GT Mask Embeddings (flat pixel vectors)",
        perplexity = perplexity,
    )

    umap_coords = umap_plot(
        pca, sel_labels,
        save_path = save_dir / "gt_umap.png",
        title     = "GT Mask Embeddings (flat pixel vectors)",
    )

    # Also save a PCA 2-D scatter for reference
    pca2d = PCA(n_components=2, random_state=42).fit_transform(flat)
    _scatter_2d(pca2d, sel_labels,
                "GT Mask Embeddings (PCA 2D)",
                save_dir / "gt_pca2d.png", method="PCA")

    return {
        "flat":   flat,
        "pca":    pca,
        "tsne":   tsne_coords,
        "umap":   umap_coords,
        "labels": sel_labels,
        "paths":  sel_paths,
    }
