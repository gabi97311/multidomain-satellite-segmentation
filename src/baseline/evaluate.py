"""Step 7 (Pipeline 5): Unified Evaluation, Confusion Matrices, TP/FP/FN Overlays, Gallery, Conv/SE Maps & results.csv."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.models import CustomUNet, SEBlock, build_model, uses_imagenet_normalization
from src.baseline.train_dl import evaluate_test_tiles_dl
from src.core.utils import (
    PROJECT_ROOT,
    decode_mask_to_rgb,
    encode_rgb_mask,
    ensure_dir,
    get_class_definitions,
    load_config,
    set_seed,
)


MAIN_MODEL_ORDER = [
    "ml_dummy",
    "ml_logreg",
    "ml_rf",
    "ml_lightgbm",
    "dl_pixel_mlp",
    "dl_custom_unet",
    "dl_se_unet",
    "dl_resnet34_unet",
    "dl_resnet34_universal",
    "dl_resnet34_pro",
    "dl_resnet34_pro_tta",
    "dl_resnet34_roadplus",
    "dl_resnet34_omni",
]


def build_results_row(
    key: str,
    rec: Dict[str, Any],
    class_names: List[str],
    is_ablation: bool = False,
) -> Dict[str, Any]:
    """Flatten one ML or DL run record into a clean tabular dictionary for results.csv."""
    val_m = rec.get("val_metrics", {})
    test_m = rec.get("test_metrics", {})
    spec = rec.get("spec", {})

    row: Dict[str, Any] = {
        "model_key": key,
        "display_name": rec.get("display_name", key),
        "family": "Ablation" if is_ablation else rec.get("family", "DL"),
        "stage": rec.get("stage", "ml" if rec.get("family") == "ML" else "dl_main"),
        "val_mIoU": round(float(val_m.get("mIoU", rec.get("best_val_mIoU", 0.0))), 5),
        "val_macro_dice": round(float(val_m.get("macro_dice", 0.0)), 5),
        "test_mIoU": round(float(test_m.get("mIoU", 0.0)), 5),
        "test_macro_dice": round(float(test_m.get("macro_dice", 0.0)), 5),
        "test_macro_precision": round(float(test_m.get("macro_precision", 0.0)), 5),
        "test_macro_recall": round(float(test_m.get("macro_recall", 0.0)), 5),
        "test_pixel_accuracy": round(float(test_m.get("pixel_accuracy", 0.0)), 5),
    }

    per_cls = test_m.get("per_class", {})
    for cname in class_names:
        c_stats = per_cls.get(cname, {})
        row[f"test_iou_{cname}"] = round(float(c_stats.get("iou", 0.0)), 5)
        row[f"test_dice_{cname}"] = round(float(c_stats.get("dice", 0.0)), 5)
        row[f"test_prec_{cname}"] = round(float(c_stats.get("precision", 0.0)), 5)
        row[f"test_rec_{cname}"] = round(float(c_stats.get("recall", 0.0)), 5)

    row.update(
        {
            "params_count": int(rec.get("params_count", 0)),
            "epoch_time_s": round(float(rec.get("epoch_time_s", 0.0)), 3),
            "latency_ms_per_tile": round(float(rec.get("latency_ms_per_tile", 0.0)), 2),
            "epochs_ran": int(rec.get("epochs_ran", 1)),
            "best_epoch": int(rec.get("best_epoch", 1)),
            "loss": spec.get("loss", "n/a"),
            "optimizer": spec.get("optimizer", "n/a"),
            "lr": spec.get("lr", "n/a"),
            "scheduler": spec.get("scheduler", "n/a"),
        }
    )
    return row


def plot_overall_comparison(df_main: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of Test mIoU, Macro Dice, Pixel Accuracy + mIoU vs Latency trade-off."""
    if df_main.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(df_main))
    w = 0.26

    axes[0].bar(x - w, df_main["test_mIoU"], width=w, label="Test mIoU", color="#2B6CB0")
    axes[0].bar(x, df_main["test_macro_dice"], width=w, label="Test Macro Dice", color="#38A169")
    axes[0].bar(x + w, df_main["test_pixel_accuracy"], width=w, label="Test Pixel Acc", color="#DD6B20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_main["display_name"], rotation=25, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Test Segmentation Performance Across ML & DL Progression")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    for _, r in df_main.iterrows():
        col = "#2F855A" if r["family"] == "ML" else "#6B46C1"
        axes[1].scatter(r["latency_ms_per_tile"], r["test_mIoU"], s=110, color=col, alpha=0.85)
        axes[1].annotate(
            r["display_name"],
            (r["latency_ms_per_tile"], r["test_mIoU"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.5,
        )
    axes[1].set_xlabel("Full-Tile Inference Latency (ms / tile)")
    axes[1].set_ylabel("Test mIoU")
    axes[1].set_title("Accuracy vs. Full-Tile Inference Latency Trade-off")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "01_model_comparison_metrics.png", dpi=180)
    plt.close(fig)


def plot_per_class_iou(df_main: pd.DataFrame, class_names: List[str], out_dir: Path) -> None:
    """Heatmap of per-class Test IoU across all main ML and DL models."""
    if df_main.empty:
        return
    cols = [f"test_iou_{c}" for c in class_names]
    mat = df_main[cols].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10, 0.7 * len(df_main) + 2.5))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=df_main["display_name"],
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        cbar_kws={"label": "Test IoU"},
    )
    ax.set_title("Per-Class Test IoU Across Classical ML, Pixel MLP, and 2D U-Nets")
    fig.tight_layout()
    fig.savefig(out_dir / "02_per_class_iou_comparison.png", dpi=180)
    plt.close(fig)


def plot_confusion_matrices(
    main_records: Dict[str, Dict[str, Any]],
    class_names: List[str],
    out_dir: Path,
) -> None:
    """Side-by-side row-normalized Test confusion matrices."""
    selected_keys = [
        k for k in ["ml_lightgbm", "dl_pixel_mlp", "dl_custom_unet", "dl_se_unet", "dl_resnet34_unet", "dl_resnet34_universal", "dl_resnet34_pro"]
        if k in main_records
    ]
    if not selected_keys:
        selected_keys = list(main_records.keys())[:5]
    if not selected_keys:
        return

    n = len(selected_keys)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.3 * nrows))
    axes_flat = np.array(axes).reshape(-1) if n > 1 else [axes]

    for idx_ax, ax in enumerate(axes_flat):
        if idx_ax >= n:
            ax.axis("off")
            continue
        k = selected_keys[idx_ax]
        rec = main_records[k]
        cm = np.array(rec["test_confusion_matrix"], dtype=np.float64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        cm_norm = cm / row_sums
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{rec['display_name']}\n(Test mIoU={rec['test_metrics']['mIoU']:.3f})", fontsize=9.5)
        ax.set_xlabel("Predicted")
        if idx_ax % ncols == 0:
            ax.set_ylabel("True Class")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Row-Normalized Pixel Confusion Matrices on Untouched Test Split", fontsize=13, y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "03_confusion_matrices_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_gallery(
    test_samples: List[Dict[str, Any]],
    main_records: Dict[str, Dict[str, Any]],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    idx_to_rgb: Dict[int, Tuple[int, int, int]],
    class_names: List[str],
    class_colors_hex: List[str],
    ignore_index: int,
    out_dir: Path,
) -> None:
    """Side-by-side gallery of Test RGB tiles, Ground Truth, and predictions across models."""
    gallery_models = [
        k for k in ["ml_lightgbm", "dl_pixel_mlp", "dl_custom_unet", "dl_se_unet", "dl_resnet34_unet", "dl_resnet34_universal", "dl_resnet34_pro"]
        if k in main_records
    ]
    if not gallery_models:
        gallery_models = list(main_records.keys())[:4]

    chosen_samples = test_samples[: min(4, len(test_samples))]
    if not chosen_samples or not gallery_models:
        return

    n_rows = len(chosen_samples)
    n_cols = 2 + len(gallery_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.9 * n_cols, 2.7 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, sample in enumerate(chosen_samples):
        img_bgr = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(sample["mask_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb_raw = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        gt_idx = encode_rgb_mask(mask_rgb_raw, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)
        gt_vis = decode_mask_to_rgb(gt_idx, idx_to_rgb)

        axes[r_i, 0].imshow(img_rgb)
        if r_i == 0:
            axes[r_i, 0].set_title("Test Aerial RGB", fontsize=10)
        axes[r_i, 0].set_ylabel(sample["sample_id"], fontsize=8)
        axes[r_i, 0].set_xticks([])
        axes[r_i, 0].set_yticks([])

        axes[r_i, 1].imshow(gt_vis)
        if r_i == 0:
            axes[r_i, 1].set_title("Ground Truth", fontsize=10)
        axes[r_i, 1].axis("off")

        for m_i, m_key in enumerate(gallery_models):
            rec = main_records[m_key]
            pred_path = PROJECT_ROOT / rec["preds_test_dir"] / f"{sample['sample_id']}_pred.npy"
            ax = axes[r_i, 2 + m_i]
            if pred_path.exists():
                pred_idx = np.load(pred_path)
                # Mask out ignored ground-truth pixels in gray for visual apples-to-apples clarity
                pred_vis = pred_idx.copy()
                pred_vis[gt_idx == ignore_index] = ignore_index
                ax.imshow(decode_mask_to_rgb(pred_vis, idx_to_rgb))
            if r_i == 0:
                ax.set_title(f"{rec['display_name']}\n(mIoU={rec['test_metrics']['mIoU']:.3f})", fontsize=9.5)
            ax.axis("off")

    patches = [mpatches.Patch(color=chex, label=cname) for cname, chex in zip(class_names, class_colors_hex)]
    patches.append(mpatches.Patch(color="#9B9B9B", label="Ignored"))
    fig.legend(handles=patches, loc="upper center", ncol=6, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(out_dir / "04_prediction_gallery.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_binary_tp_fp_fn_overlay(
    img_rgb: np.ndarray,
    gt_idx: np.ndarray,
    pred_idx: np.ndarray,
    target_class: int,
    ignore_index: int,
) -> np.ndarray:
    """Create RGB error map: Green = TP, Red = FP, Yellow = FN, dimmed grayscale background = TN."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32) * 0.45
    valid = gt_idx != ignore_index
    gt_pos = (gt_idx == target_class) & valid
    pr_pos = (pred_idx == target_class) & valid

    tp = gt_pos & pr_pos
    fp = (~gt_pos) & pr_pos & valid
    fn = gt_pos & (~pr_pos)

    out = base.copy()
    out[tp] = [46, 204, 113]   # Green: True Positive
    out[fp] = [231, 76, 60]    # Red: False Positive
    out[fn] = [241, 196, 15]   # Yellow: False Negative
    return np.clip(out, 0, 255).astype(np.uint8)


def plot_tp_fp_fn_overlays(
    test_samples: List[Dict[str, Any]],
    main_records: Dict[str, Dict[str, Any]],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    class_names: List[str],
    ignore_index: int,
    out_dir: Path,
) -> None:
    """Compare Best ML vs Best DL with overall accuracy map and Building/Road TP/FP/FN boundary overlays."""
    ml_candidates = [v for k, v in main_records.items() if v.get("family") == "ML" and "preds_test_dir" in v]
    dl_candidates = [v for k, v in main_records.items() if v.get("family") == "DL" and "preds_test_dir" in v]
    if not ml_candidates or not dl_candidates or not test_samples:
        return

    best_ml = max(ml_candidates, key=lambda r: r["test_metrics"]["mIoU"])
    best_dl = max(dl_candidates, key=lambda r: r["test_metrics"]["mIoU"])
    sample = test_samples[0]

    img_bgr = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
    mask_bgr = cv2.imread(sample["mask_path"], cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gt_idx = encode_rgb_mask(
        cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB), rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False
    )

    ml_pred_path = PROJECT_ROOT / best_ml["preds_test_dir"] / f"{sample['sample_id']}_pred.npy"
    dl_pred_path = PROJECT_ROOT / best_dl["preds_test_dir"] / f"{sample['sample_id']}_pred.npy"
    if not (ml_pred_path.exists() and dl_pred_path.exists()):
        return

    ml_pred = np.load(ml_pred_path)
    dl_pred = np.load(dl_pred_path)

    bldg_idx = class_names.index("Building")
    road_idx = class_names.index("Road")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for row_i, (rec, pred) in enumerate([(best_ml, ml_pred), (best_dl, dl_pred)]):
        # Col 0: Global Correct (Green) vs Misclassified (Red)
        valid = gt_idx != ignore_index
        global_vis = (img_rgb.astype(np.float32) * 0.45).copy()
        correct = (pred == gt_idx) & valid
        wrong = (pred != gt_idx) & valid
        global_vis[correct] = 0.55 * img_rgb[correct] + 0.45 * np.array([46, 204, 113])
        global_vis[wrong] = 0.35 * img_rgb[wrong] + 0.65 * np.array([231, 76, 60])

        axes[row_i, 0].imshow(np.clip(global_vis, 0, 255).astype(np.uint8))
        axes[row_i, 0].set_title(f"{rec['display_name']} — All Classes (Green=OK, Red=Err)", fontsize=10)
        axes[row_i, 1].imshow(make_binary_tp_fp_fn_overlay(img_rgb, gt_idx, pred, bldg_idx, ignore_index))
        axes[row_i, 1].set_title(f"{rec['display_name']} — Building TP/FP/FN", fontsize=10)
        axes[row_i, 2].imshow(make_binary_tp_fp_fn_overlay(img_rgb, gt_idx, pred, road_idx, ignore_index))
        axes[row_i, 2].set_title(f"{rec['display_name']} — Road TP/FP/FN", fontsize=10)
        for c in range(3):
            axes[row_i, c].axis("off")

    legend_patches = [
        mpatches.Patch(color="#2ECC71", label="TP (True Positive)"),
        mpatches.Patch(color="#E74C3C", label="FP (False Positive)"),
        mpatches.Patch(color="#F1C40F", label="FN (False Negative)"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", ncol=3, fontsize=10.5, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(f"Boundary & Object Error Diagnostics on {sample['sample_id']}", fontsize=13, y=1.04)
    fig.tight_layout()
    fig.savefig(out_dir / "05_tp_fp_fn_overlays.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_conv_and_se_feature_maps(
    test_samples: List[Dict[str, Any]],
    main_records: Dict[str, Dict[str, Any]],
    stats_data: Dict[str, Any],
    patch_size: int,
    num_classes: int,
    out_dir: Path,
) -> None:
    """Visualize first-layer Conv feature maps and SE-UNet top/bottom excited channel maps."""
    if not test_samples:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_bgr = cv2.imread(test_samples[0]["image_path"], cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = img_rgb.shape
    crop = img_rgb[: min(h, patch_size), : min(w, patch_size)]
    if crop.shape[0] < patch_size or crop.shape[1] < patch_size:
        crop = cv2.copyMakeBorder(
            crop, 0, max(0, patch_size - crop.shape[0]), 0, max(0, patch_size - crop.shape[1]), cv2.BORDER_REFLECT_101
        )

    # 1. Conv1 feature maps (from ResNet-34 U-Net if available, else Custom U-Net)
    conv_rec = main_records.get("dl_resnet34_unet") or main_records.get("dl_custom_unet")
    if conv_rec is not None:
        arch = conv_rec["arch"]
        use_imnet = uses_imagenet_normalization(arch)
        mean = np.array(
            stats_data["imagenet_rgb_mean"] if use_imnet else stats_data["train_rgb_mean"], dtype=np.float32
        ).reshape(1, 1, 3)
        std = np.array(
            stats_data["imagenet_rgb_std"] if use_imnet else stats_data["train_rgb_std"], dtype=np.float32
        ).reshape(1, 1, 3)
        x_np = ((crop.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None, ...]
        x_t = torch.from_numpy(np.ascontiguousarray(x_np)).to(device)

        model = build_model(arch, num_classes=num_classes).to(device)
        ckpt = torch.load(PROJECT_ROOT / conv_rec["checkpoint_path"], map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        captured: List[torch.Tensor] = []
        if arch == "resnet34_unet":
            target_layer = model.encoder.relu
        else:
            target_layer = model.enc1

        handle = target_layer.register_forward_hook(lambda _m, _inp, out: captured.append(out.detach().cpu()))
        _ = model(x_t)
        handle.remove()

        if captured:
            fmap = captured[0][0].numpy()  # (C, H', W')
            energies = fmap.std(axis=(1, 2))
            top_idxs = np.argsort(energies)[::-1][:15]

            fig, axes = plt.subplots(4, 4, figsize=(12, 12))
            axes[0, 0].imshow(crop)
            axes[0, 0].set_title("Input 512x512 RGB Crop", fontsize=10)
            axes[0, 0].axis("off")

            for plot_i, ch_i in enumerate(top_idxs, start=1):
                ax = axes[plot_i // 4, plot_i % 4]
                ax.imshow(fmap[ch_i], cmap="viridis")
                ax.set_title(f"Conv1 Ch #{ch_i} (std={energies[ch_i]:.2f})", fontsize=9)
                ax.axis("off")

            fig.suptitle(f"First-Layer Conv+BN+ReLU Feature Maps — {conv_rec['display_name']}", fontsize=13)
            fig.tight_layout()
            fig.savefig(out_dir / "06_conv1_feature_maps.png", dpi=170)
            plt.close(fig)

    # 2. SE-UNet channel excitation weights + highest vs lowest weighted channel maps
    se_rec = main_records.get("dl_se_unet")
    if se_rec is not None:
        mean = np.array(stats_data["train_rgb_mean"], dtype=np.float32).reshape(1, 1, 3)
        std = np.array(stats_data["train_rgb_std"], dtype=np.float32).reshape(1, 1, 3)
        x_np = ((crop.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None, ...]
        x_t = torch.from_numpy(np.ascontiguousarray(x_np)).to(device)

        se_model: CustomUNet = build_model("se_unet", num_classes=num_classes).to(device)  # type: ignore
        ckpt = torch.load(PROJECT_ROOT / se_rec["checkpoint_path"], map_location=device, weights_only=True)
        se_model.load_state_dict(ckpt["model_state_dict"])
        se_model.eval()

        # Record attention on decoder stage dec1 (se_d1, full 512x512 spatial resolution, 32 channels)
        target_se: SEBlock = se_model.se_d1  # type: ignore
        target_se.record_attention = True
        _ = se_model(x_t)
        target_se.record_attention = False

        if target_se.last_weights is not None and target_se.last_features is not None:
            weights = target_se.last_weights[0].numpy()       # (C,)
            feats = target_se.last_features[0].numpy()        # (C, H, W)
            order = np.argsort(weights)
            lowest_3 = order[:3]
            highest_3 = order[-3:][::-1]

            fig = plt.figure(figsize=(15, 8.5))
            gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1, 1, 1])

            ax_bar = fig.add_subplot(gs[:, 0])
            sorted_idx = order
            colors = ["#E53E3E" if i in lowest_3 else ("#38A169" if i in highest_3 else "#4A5568") for i in sorted_idx]
            ax_bar.barh([f"Ch {i}" for i in sorted_idx], weights[sorted_idx], color=colors)
            ax_bar.set_xlabel("SE Excitation Gate Weight (0..1)")
            ax_bar.set_title("SEBlock Channel Weights (dec1)")
            ax_bar.grid(axis="x", alpha=0.3)

            for idx_col, ch in enumerate(highest_3):
                ax = fig.add_subplot(gs[0, 1 + idx_col])
                ax.imshow(feats[ch], cmap="magma")
                ax.set_title(f"TOP Amplified Ch {ch}\n(SE weight={weights[ch]:.3f})", fontsize=9.5)
                ax.axis("off")

            for idx_col, ch in enumerate(lowest_3):
                ax = fig.add_subplot(gs[1, 1 + idx_col])
                ax.imshow(feats[ch], cmap="magma")
                ax.set_title(f"LOW Suppressed Ch {ch}\n(SE weight={weights[ch]:.3f})", fontsize=9.5)
                ax.axis("off")

            fig.suptitle("SE-UNet Channel Attention Interpretability: Amplified vs. Suppressed Feature Maps", fontsize=13)
            fig.tight_layout()
            fig.savefig(out_dir / "07_se_channel_attention_maps.png", dpi=175)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        split_data = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)

    class_names, rgb_to_idx, idx_to_rgb = get_class_definitions(cfg)
    classes_cfg = cfg["data"]["classes"]
    class_colors_hex = [
        (classes_cfg[i] if i in classes_cfg else classes_cfg[str(i)])["hex"]
        for i in range(len(class_names))
    ]
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])
    patch_size = int(cfg["data"]["patch_size"])

    ml_summary_path = PROJECT_ROOT / (
        "checkpoints/smoke_ml/ml_results.json" if args.smoke else f"{cfg['ml']['models_dir']}/ml_results.json"
    )
    dl_reg_path = PROJECT_ROOT / (
        "checkpoints/smoke_dl/run_registry.json" if args.smoke else cfg["dl"]["registry_file"]
    )

    main_records: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []

    if ml_summary_path.exists():
        with open(ml_summary_path, "r", encoding="utf-8") as f:
            ml_data = json.load(f)
        for k, rec in ml_data.get("models", {}).items():
            main_records[k] = rec
            rows.append(build_results_row(k, rec, class_names, is_ablation=False))

    if dl_reg_path.exists():
        with open(dl_reg_path, "r", encoding="utf-8") as f:
            dl_reg = json.load(f)
        aliases = dl_reg.get("aliases", {})
        runs_by_hash = dl_reg.get("runs_by_hash", {})

        # Main 4 DL progression models
        for main_key in ["dl_pixel_mlp", "dl_custom_unet", "dl_se_unet", "dl_resnet34_unet"]:
            h = aliases.get(main_key)
            if h and h in runs_by_hash:
                rec = runs_by_hash[h]
                main_records[main_key] = rec
                rows.append(build_results_row(main_key, rec, class_names, is_ablation=False))

        # Include Universal (Dubai + LandCover.ai) ResNet-34 U-Net if trained
        univ_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "universal_results.json"
        if univ_json.exists() and not args.smoke:
            with open(univ_json, "r", encoding="utf-8") as f:
                u_data = json.load(f)
            u_ckpt_path = PROJECT_ROOT / u_data["checkpoint_path"]
            if u_ckpt_path.exists():
                preds_dir = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_universal"
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                u_model = build_model("resnet34_unet", num_classes=num_classes).to(device)
                u_ckpt = torch.load(u_ckpt_path, map_location=device, weights_only=True)
                u_model.load_state_dict(u_ckpt["model_state_dict"])
                u_model.eval()
                u_test_m, u_test_cm, u_lat_ms = evaluate_test_tiles_dl(
                    model=u_model,
                    test_samples=split_data["samples"]["test"],
                    stats_data=stats_data,
                    use_imagenet=True,
                    patch_size=patch_size,
                    rgb_to_idx=rgb_to_idx,
                    class_names=class_names,
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    device=device,
                    use_amp=True,
                    save_preds_dir=preds_dir,
                )
                u_rec = {
                    "arch": "resnet34_unet",
                    "display_name": "U-Net (ResNet-34) Universal",
                    "family": "DL",
                    "stage": "universal_finetune",
                    "params_count": int(u_data.get("params_count", 24436949)),
                    "epoch_time_s": round(float(u_data.get("total_train_time_s", 0.0)) / max(int(u_data.get("epochs_ran", 1)), 1), 3),
                    "latency_ms_per_tile": round(u_lat_ms, 2),
                    "epochs_ran": int(u_data.get("epochs_ran", 20)),
                    "best_epoch": int(u_data.get("best_epoch", 19)),
                    "best_val_mIoU": float(u_data.get("best_dubai_val_mIoU", 0.0)),
                    "val_metrics": {"mIoU": float(u_data.get("best_dubai_val_mIoU", 0.0)), "macro_dice": 0.0},
                    "test_metrics": u_test_m,
                    "test_confusion_matrix": u_test_cm.tolist(),
                    "checkpoint_path": u_data["checkpoint_path"],
                    "preds_test_dir": str(preds_dir.relative_to(PROJECT_ROOT)),
                    "spec": {"loss": "ce_dice", "optimizer": "adamw", "lr": 0.0001, "scheduler": "cosine"},
                }
                main_records["dl_resnet34_universal"] = u_rec
                rows.append(build_results_row("dl_resnet34_universal", u_rec, class_names, is_ablation=False))

        # Include Tri-Domain Pro (Dubai + LandCover.ai + LoveDA Urban) if trained
        pro_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_results.json"
        if pro_json.exists() and not args.smoke:
            with open(pro_json, "r", encoding="utf-8") as f:
                p_data = json.load(f)
            p_ckpt_path = PROJECT_ROOT / p_data["checkpoint_path"]
            if p_ckpt_path.exists():
                preds_dir = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_pro"
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                p_model = build_model("resnet34_unet", num_classes=num_classes).to(device)
                p_ckpt = torch.load(p_ckpt_path, map_location=device, weights_only=True)
                p_model.load_state_dict(p_ckpt["model_state_dict"])
                p_model.eval()
                p_test_m, p_test_cm, p_lat_ms = evaluate_test_tiles_dl(
                    model=p_model,
                    test_samples=split_data["samples"]["test"],
                    stats_data=stats_data,
                    use_imagenet=True,
                    patch_size=patch_size,
                    rgb_to_idx=rgb_to_idx,
                    class_names=class_names,
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    device=device,
                    use_amp=True,
                    save_preds_dir=preds_dir,
                )
                p_rec = {
                    "arch": "resnet34_unet",
                    "display_name": "U-Net (ResNet-34) Pro (+LoveDA)",
                    "family": "DL",
                    "stage": "tridomain_pro_finetune",
                    "params_count": int(p_data.get("params_count", 24436949)),
                    "epoch_time_s": round(float(p_data.get("total_train_time_s", 0.0)) / max(int(p_data.get("epochs_ran", 1)), 1), 3),
                    "latency_ms_per_tile": round(p_lat_ms, 2),
                    "epochs_ran": int(p_data.get("epochs_ran", 15)),
                    "best_epoch": int(p_data.get("best_epoch", 1)),
                    "best_val_mIoU": float(p_data.get("best_dubai_val_mIoU", 0.0)),
                    "val_metrics": {"mIoU": float(p_data.get("best_dubai_val_mIoU", 0.0)), "macro_dice": 0.0},
                    "test_metrics": p_test_m,
                    "test_confusion_matrix": p_test_cm.tolist(),
                    "checkpoint_path": p_data["checkpoint_path"],
                    "preds_test_dir": str(preds_dir.relative_to(PROJECT_ROOT)),
                    "spec": {"loss": "ce_dice", "optimizer": "adamw", "lr": 0.00008, "scheduler": "cosine"},
                }
                main_records["dl_resnet34_pro"] = p_rec
                rows.append(build_results_row("dl_resnet34_pro", p_rec, class_names, is_ablation=False))

        # Include Option 1: Pro + D4-TTA + Val-Calibrated Road Prior (separate model record)
        pro_tta_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_tta_results.json"
        if pro_tta_json.exists() and not args.smoke:
            with open(pro_tta_json, "r", encoding="utf-8") as f:
                pt_data = json.load(f)
            pt_dubai = pt_data["domains"]["dubai"]
            pt_preds_dir = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_pro_tta"
            pt_rec = {
                "arch": "resnet34_unet",
                "display_name": "U-Net (ResNet-34) Pro + TTA",
                "family": "DL",
                "stage": "tta_road_calibration",
                "params_count": 24436949,
                "epoch_time_s": 0.0,
                "latency_ms_per_tile": float(pt_data.get("latency_ms_per_tile", 696.9)),
                "epochs_ran": 0,
                "best_epoch": 0,
                "best_val_mIoU": float(pt_data.get("dubai_val_mIoU", 0.0)),
                "val_metrics": {"mIoU": float(pt_data.get("dubai_val_mIoU", 0.0)), "macro_dice": 0.0},
                "test_metrics": pt_dubai,
                "test_confusion_matrix": pt_data["dubai_test_cm"],
                "checkpoint_path": pt_data["base_checkpoint_path"],
                "preds_test_dir": str(pt_preds_dir.relative_to(PROJECT_ROOT)),
                "spec": {"loss": "ce_dice", "optimizer": "d4_tta_val_prior", "lr": "+0.45_road", "scheduler": "hann_256"},
            }
            main_records["dl_resnet34_pro_tta"] = pt_rec
            rows.append(build_results_row("dl_resnet34_pro_tta", pt_rec, class_names, is_ablation=False))

        # Include Option 2: 4th-gen Road+ model (Dubai + LandCover + LoveDA + Massachusetts Roads)
        rp_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "roadplus_results.json"
        if rp_json.exists() and not args.smoke:
            with open(rp_json, "r", encoding="utf-8") as f:
                rp_data = json.load(f)
            rp_ckpt_path = PROJECT_ROOT / rp_data["checkpoint_path"]
            if rp_ckpt_path.exists():
                preds_dir = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_roadplus"
                rp_rec = {
                    "arch": "resnet34_unet",
                    "display_name": "U-Net (ResNet-34) Road+ (+MassRoads)",
                    "family": "DL",
                    "stage": "roadplus_4domain_finetune",
                    "params_count": int(rp_data.get("params_count", 24436949)),
                    "epoch_time_s": round(float(rp_data.get("total_train_time_s", 0.0)) / max(int(rp_data.get("epochs_ran", 1)), 1), 3),
                    "latency_ms_per_tile": float(rp_data.get("latency_ms_per_tile", 92.0)),
                    "epochs_ran": int(rp_data.get("epochs_ran", 12)),
                    "best_epoch": int(rp_data.get("best_epoch", 1)),
                    "best_val_mIoU": float(rp_data.get("best_dubai_val_mIoU", 0.0)),
                    "val_metrics": {"mIoU": float(rp_data.get("best_dubai_val_mIoU", 0.0)), "macro_dice": 0.0},
                    "test_metrics": rp_data["domains"]["dubai"],
                    "test_confusion_matrix": rp_data["dubai_test_cm"],
                    "checkpoint_path": rp_data["checkpoint_path"],
                    "preds_test_dir": str(preds_dir.relative_to(PROJECT_ROOT)),
                    "spec": {"loss": "hybrid_roadplus", "optimizer": "adamw", "lr": 0.000065, "scheduler": "cosine"},
                }
                main_records["dl_resnet34_roadplus"] = rp_rec
                rows.append(build_results_row("dl_resnet34_roadplus", rp_rec, class_names, is_ablation=False))

        # Include 5th-gen Omni model (Buildings + Roads + High-Res Diverse Water)
        om_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "omni_results.json"
        if om_json.exists() and not args.smoke:
            with open(om_json, "r", encoding="utf-8") as f:
                om_data = json.load(f)
            om_ckpt_path = PROJECT_ROOT / om_data["checkpoint_path"]
            if om_ckpt_path.exists():
                preds_dir = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_omni"
                om_rec = {
                    "arch": "resnet34_unet",
                    "display_name": "U-Net (ResNet-34) Omni (5-Domain)",
                    "family": "DL",
                    "stage": "omni_5domain_finetune",
                    "params_count": int(om_data.get("params_count", 24436949)),
                    "epoch_time_s": round(float(om_data.get("total_train_time_s", 0.0)) / max(int(om_data.get("epochs_ran", 1)), 1), 3),
                    "latency_ms_per_tile": float(om_data.get("latency_ms_per_tile", 95.0)),
                    "epochs_ran": int(om_data.get("epochs_ran", 10)),
                    "best_epoch": int(om_data.get("best_epoch", 1)),
                    "best_val_mIoU": float(om_data.get("best_dubai_val_mIoU", 0.0)),
                    "val_metrics": {"mIoU": float(om_data.get("best_dubai_val_mIoU", 0.0)), "macro_dice": 0.0},
                    "test_metrics": om_data["domains"]["dubai"],
                    "test_confusion_matrix": om_data["dubai_test_cm"],
                    "checkpoint_path": om_data["checkpoint_path"],
                    "preds_test_dir": str(preds_dir.relative_to(PROJECT_ROOT)),
                    "spec": {"loss": "omni_hybrid_5dom", "optimizer": "adamw_soup", "lr": 0.000065, "scheduler": "cosine"},
                }
                main_records["dl_resnet34_omni"] = om_rec
                rows.append(build_results_row("dl_resnet34_omni", om_rec, class_names, is_ablation=False))

        # All ablation tags
        for alias_tag, h in sorted(aliases.items()):
            if alias_tag.startswith("abl_") and h in runs_by_hash:
                rec = dict(runs_by_hash[h])
                rec["display_name"] = f"ResNet34-UNet [{alias_tag}]"
                rows.append(build_results_row(alias_tag, rec, class_names, is_ablation=True))

    if not rows:
        raise RuntimeError("No trained ML or DL results found to evaluate!")

    df = pd.DataFrame(rows)
    csv_path = PROJECT_ROOT / ("checkpoints/smoke_results.csv" if args.smoke else cfg["outputs"]["results_csv"])
    df.to_csv(csv_path, index=False)
    print(f"Saved evaluation table ({len(df)} rows) to {csv_path}", flush=True)

    df_main = df[df["family"].isin(["ML", "DL"])].copy()
    order_map = {k: i for i, k in enumerate(MAIN_MODEL_ORDER)}
    df_main["_ord"] = df_main["model_key"].map(lambda k: order_map.get(k, 99))
    df_main = df_main.sort_values("_ord").drop(columns=["_ord"])

    print("\n=== MAIN BENCHMARK SUMMARY (TEST SPLIT) ===", flush=True)
    cols_show = ["display_name", "val_mIoU", "test_mIoU", "test_macro_dice", "test_pixel_accuracy", "params_count", "latency_ms_per_tile"]
    print(df_main[cols_show].to_string(index=False), flush=True)

    out_dir = ensure_dir(
        PROJECT_ROOT / cfg["outputs"]["figures_dir"] / ("smoke_eval" if args.smoke else "eval")
    )
    test_samples = split_data["samples"]["test"][:1] if args.smoke else split_data["samples"]["test"]

    plot_overall_comparison(df_main, out_dir)
    plot_per_class_iou(df_main, class_names, out_dir)
    plot_confusion_matrices(main_records, class_names, out_dir)
    plot_prediction_gallery(
        test_samples, main_records, rgb_to_idx, idx_to_rgb, class_names, class_colors_hex, ignore_index, out_dir
    )
    plot_tp_fp_fn_overlays(test_samples, main_records, rgb_to_idx, class_names, ignore_index, out_dir)
    plot_conv_and_se_feature_maps(test_samples, main_records, stats_data, patch_size, num_classes, out_dir)

    # Copy ML feature importances chart into figures/eval/ if present
    ml_imp_fig = PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "ml" / "ml_feature_importances.png"
    if ml_imp_fig.exists() and not args.smoke:
        import shutil
        shutil.copy2(ml_imp_fig, out_dir / "08_ml_feature_importances.png")

    if not args.smoke:
        mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
        mlflow.set_experiment(cfg["project"]["mlflow_experiment"])
        with mlflow.start_run(run_name="99_Final_Evaluation_Summary"):
            mlflow.set_tags({"stage": "evaluation", "data_version": cfg["project"]["data_version"]})
            if not df_main.empty:
                best_row = df_main.sort_values("val_mIoU", ascending=False).iloc[0]
                mlflow.log_param("selected_best_model_by_val", best_row["display_name"])
                mlflow.log_metrics(
                    {
                        "best_model_val_mIoU": float(best_row["val_mIoU"]),
                        "best_model_test_mIoU": float(best_row["test_mIoU"]),
                        "best_model_test_dice": float(best_row["test_macro_dice"]),
                    }
                )
            mlflow.log_artifact(str(csv_path))
            mlflow.log_artifacts(str(out_dir), artifact_path="eval_figures")
    print(f"Saved all evaluation & XAI figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
