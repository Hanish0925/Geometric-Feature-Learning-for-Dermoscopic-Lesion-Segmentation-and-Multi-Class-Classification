"""
Week 2 – Lesion Segmentation  |  Main Pipeline Runner
======================================================

Runs the full pipeline end-to-end:
  1. Build data loaders (base aug + brightness aug)
  2. Train U-Net and U-Net++ for each aug mode
  3. Evaluate on validation set (Dice, IoU, Precision, Recall)
  4. Generate overlay visualisations
  5. Run Grad-CAM on representative images
  6. Compute vector embeddings of GT masks
  7. Perform error analysis and generate HTML report

Usage
-----
    python main.py [--epochs N] [--arch unet|unetpp|both] [--device cpu|cuda|mps]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Add parent to path so we can import config
sys.path.insert(0, str(Path(__file__).parent.parent))

import config as cfg
from src.dataset import get_loaders
from src.model import build_model
from src.train import Trainer
from src.evaluate import evaluate_model, class_wise_metrics, save_metrics, compare_experiments
from src.visualize import save_overlay_grid, plot_training_curves, plot_metric_comparison
from src.gradcam import run_gradcam_batch
from src.embeddings import run_gt_embedding_pipeline
from src.error_analysis import analyse_dataset, error_summary, plot_error_examples, generate_report


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    p = argparse.ArgumentParser(description="Week 2 Segmentation Pipeline")
    p.add_argument("--epochs",  type=int, default=cfg.NUM_EPOCHS,
                   help="number of training epochs")
    p.add_argument("--arch",    default="both",
                   choices=["unet", "unetpp", "both"],
                   help="architecture to train")
    p.add_argument("--device",  default=None,
                   help="cpu | cuda | mps  (auto-detected if not set)")
    p.add_argument("--aug",     default="both",
                   choices=["base", "brightness", "both"],
                   help="augmentation mode(s) to run")
    p.add_argument("--skip-train", action="store_true",
                   help="skip training and load existing checkpoints")
    return p.parse_args()


def main():
    args    = parse_args()
    device  = args.device or get_device()
    print(f"\n{'='*60}")
    print(f"  Week 2 – Lesion Segmentation Pipeline")
    print(f"  Device : {device}")
    print(f"  Epochs : {args.epochs}")
    print(f"{'='*60}\n")

    archs    = cfg.ARCHITECTURES if args.arch == "both" else [args.arch]
    aug_modes = cfg.AUG_MODES     if args.aug == "both"  else [args.aug]

    all_mean_metrics: dict = {}
    histories:        dict = {}

    # ── Step 1: Train ────────────────────────────────────────────────────────
    for arch in archs:
        for aug_mode in aug_modes:
            exp_name = f"{arch}_{aug_mode}"
            print(f"\n{'─'*50}")
            print(f"Experiment: {exp_name}")
            print(f"{'─'*50}")

            train_loader, val_loader, label_map = get_loaders(
                train_imgs   = cfg.TRAIN_IMGS,
                train_masks  = cfg.TRAIN_MASKS,
                metadata_csv = cfg.METADATA_CSV,
                img_size     = cfg.IMG_SIZE,
                batch_size   = cfg.BATCH_SIZE,
                train_split  = cfg.TRAIN_SPLIT,
                aug_mode     = aug_mode,
                seed         = cfg.SEED,
            )

            model = build_model(arch=arch, features=cfg.ENC_CHANNELS)

            trainer = Trainer(
                model        = model,
                train_loader = train_loader,
                val_loader   = val_loader,
                ckpt_dir     = cfg.CKPT_DIR,
                device       = device,
                lr           = cfg.LR,
                weight_decay = cfg.WEIGHT_DECAY,
                num_epochs   = args.epochs,
                loss_name    = cfg.LOSS_FN,
                bce_weight   = cfg.BCE_WEIGHT,
                experiment   = exp_name,
            )

            if not args.skip_train:
                history = trainer.fit()
                histories[exp_name] = history

                # Save training curves
                plot_training_curves(
                    history,
                    save_path = cfg.OUT_DIR / "plots" / f"{exp_name}_training.png",
                    title     = f"Training – {exp_name}",
                )

            # Load best checkpoint
            trainer.load_best()

            # ── Step 2: Evaluate ──────────────────────────────────────────
            per_img_df, mean_m, preds_np, gts_np, meta = evaluate_model(
                model     = model,
                loader    = val_loader,
                device    = device,
                threshold = cfg.THRESHOLD,
            )

            class_df = class_wise_metrics(per_img_df)
            save_metrics(per_img_df, class_df, cfg.METRICS_DIR, exp_name)
            all_mean_metrics[exp_name] = mean_m

            print(f"\n[Results] {exp_name}:")
            print(f"  Dice={mean_m['dice']:.4f}  IoU={mean_m['iou']:.4f}  "
                  f"Precision={mean_m['precision']:.4f}  Recall={mean_m['recall']:.4f}")
            print(f"\n  Class-wise:\n{class_df.to_string()}")

            # ── Step 3: Overlay visualisations ────────────────────────────
            n_show = 16
            imgs_t  = []
            gts_l   = []
            preds_l = []
            titles  = []

            for batch in val_loader:
                b_imgs, b_masks, b_ids, b_lbls = batch
                for k in range(b_imgs.shape[0]):
                    if len(imgs_t) >= n_show:
                        break
                    imgs_t.append(b_imgs[k])
                    gts_l.append(b_masks[k].numpy())
                    prob = torch.sigmoid(
                        model(b_imgs[k:k+1].to(device)).detach().cpu()
                    ).numpy()[0]
                    preds_l.append((prob > cfg.THRESHOLD).astype(np.float32))
                    titles.append(f"{b_ids[k]} ({b_lbls[k]})")
                if len(imgs_t) >= n_show:
                    break

            save_overlay_grid(
                images     = imgs_t,
                gt_masks   = gts_l,
                pred_masks = preds_l,
                save_path  = cfg.OVERLAY_DIR / f"{exp_name}_overlays.png",
                titles     = titles,
                n_samples  = n_show,
            )

            # ── Step 4: Grad-CAM ──────────────────────────────────────────
            gcam_imgs  = []
            gcam_gts   = []
            gcam_preds = []
            gcam_ids   = []
            gcam_lbls  = []

            for batch in val_loader:
                b_imgs, b_masks, b_ids, b_lbls = batch
                for k in range(b_imgs.shape[0]):
                    if len(gcam_imgs) >= 20:
                        break
                    gcam_imgs.append(b_imgs[k:k+1])
                    gcam_gts.append(b_masks[k].numpy())
                    prob = torch.sigmoid(
                        model(b_imgs[k:k+1].to(device)).detach().cpu()
                    ).numpy()[0]
                    gcam_preds.append((prob > cfg.THRESHOLD).astype(np.float32))
                    gcam_ids.append(b_ids[k])
                    gcam_lbls.append(b_lbls[k])
                if len(gcam_imgs) >= 20:
                    break

            # Target layer: deepest encoder block
            if hasattr(model, "encoder") and len(model.encoder) > 0:
                target_layer = model.encoder[-1]
            else:
                target_layer = list(model.enc.children())[-1] if hasattr(model, "enc") else None

            if target_layer is not None:
                gcam_imgs_t  = torch.cat(gcam_imgs, dim=0)
                gcam_gts_t   = torch.from_numpy(np.stack(gcam_gts,  axis=0))
                gcam_preds_np = np.stack(gcam_preds, axis=0)

                run_gradcam_batch(
                    model        = model,
                    target_layer = target_layer,
                    images       = gcam_imgs_t,
                    gt_masks     = gcam_gts_t,
                    pred_masks   = gcam_preds_np,
                    image_ids    = gcam_ids,
                    dx_labels    = gcam_lbls,
                    save_dir     = cfg.GRADCAM_DIR / exp_name,
                    device       = device,
                    max_samples  = 20,
                )

            # ── Step 5: Error Analysis ────────────────────────────────────
            from src.visualize import tensor_to_rgb

            images_rgb = [tensor_to_rgb(imgs_t[i]) for i in range(len(imgs_t))]
            gts_bin    = [(g[0] > 0.5).astype(np.uint8) for g in gts_l]
            preds_bin  = [(p[0] > 0.5).astype(np.uint8) for p in preds_l]
            err_ids    = [t.split(" (")[0] for t in titles]
            err_lbls   = [t.split("(")[-1].replace(")", "") for t in titles]

            err_df = analyse_dataset(
                pred_masks = np.stack([p[np.newaxis] for p in preds_bin], 0),
                gt_masks   = np.stack([g[np.newaxis] for g in gts_bin],   0),
                image_ids  = err_ids,
                labels     = err_lbls,
                threshold  = cfg.THRESHOLD,
            )
            err_sum = error_summary(err_df)

            # Assign dominant error type per image
            def _error_type(row):
                if row["over_segmented"]:
                    return "over_seg"
                if row["boundary_leakage"]:
                    return "boundary_leakage"
                if row["missed_lesion"]:
                    return "missed"
                return "none"

            error_types = err_df.apply(_error_type, axis=1).tolist()

            plot_error_examples(
                images      = images_rgb,
                gt_masks    = gts_bin,
                pred_masks  = preds_bin,
                error_types = error_types,
                image_ids   = err_ids,
                save_path   = cfg.REPORTS_DIR / f"{exp_name}_error_examples.png",
                n_per_type  = 3,
            )

            generate_report(
                df         = err_df,
                summary    = err_sum,
                save_dir   = cfg.REPORTS_DIR,
                experiment = exp_name,
            )

    # ── Step 6: Experiment comparison table ──────────────────────────────────
    if len(all_mean_metrics) > 1:
        compare_experiments(all_mean_metrics, cfg.METRICS_DIR)
        plot_metric_comparison(
            all_mean_metrics,
            save_path = cfg.OUT_DIR / "plots" / "experiment_comparison.png",
        )

    # ── Step 7: GT Mask Embeddings ───────────────────────────────────────────
    print("\n[Embeddings] Running GT mask embedding pipeline …")
    mask_files  = sorted(cfg.TRAIN_MASKS.glob("*.png"))
    import pandas as pd
    meta_df = pd.read_csv(cfg.METADATA_CSV) if cfg.METADATA_CSV.exists() else None

    def _label(stem):
        if meta_df is None:
            return "unknown"
        row = meta_df[meta_df["image_id"] == stem.replace("_segmentation", "")]
        return row["dx"].iloc[0] if len(row) else "unknown"

    embed_labels = [_label(p.stem) for p in mask_files[:cfg.EMBED_N_SAMPLES]]

    run_gt_embedding_pipeline(
        mask_paths  = mask_files[:cfg.EMBED_N_SAMPLES],
        labels      = embed_labels,
        save_dir    = cfg.EMBED_DIR,
        img_size    = (64, 64),
        n_samples   = cfg.EMBED_N_SAMPLES,
        perplexity  = cfg.TSNE_PERPLEXITY,
    )

    print("\n" + "="*60)
    print("  Pipeline complete!")
    print(f"  Outputs → {cfg.OUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
