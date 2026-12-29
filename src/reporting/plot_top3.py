"""
Dedicated deep comparison of our Top-3 Best Models:
  1. v1: U-Net (ResNet-34) [Dubai Only]
  2. v2: U-Net (ResNet-34) Universal [+LandCover.ai]
  3. v3: U-Net (ResNet-34) Pro [+LoveDA Urban]
Generates 3 high-resolution comparison charts in figures/top3/ (and copies to figures/eval/)
plus saves cache/top3_comparison.json for the React dashboard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.losses import build_loss
from src.core.models import build_model
from src.baseline.train_dl import evaluate_test_tiles_dl, load_registry, predict_full_tile_dl, validate_epoch
from src.core.utils import (
    PROJECT_ROOT,
    decode_mask_to_rgb,
    encode_rgb_mask,
    ensure_dir,
    get_class_definitions,
    load_config,
    set_seed,
)


def plot_top3_quantitative(
    models_data: List[Dict[str, Any]],
    class_names: List[str],
    out_path: Path,
) -> None:
    """3-panel quantitative comparison: Cross-Domain mIoU, Per-Class IoU on Dubai, and Per-Class Mean Across 3 Domains."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    colors = ["#64748B", "#2563EB", "#059669"]
    labels_short = [m["short_label"] for m in models_data]

    # Panel 1: mIoU across Dubai Test, LandCover.ai Test, LoveDA Urban Test, and 3-Domain Macro Mean
    dom_labels = ["Dubai\nTest", "LandCover.ai\nTest", "LoveDA Urban\nTest", "Среднее по\n3 доменам"]
    x = np.arange(len(dom_labels))
    w = 0.25
    for idx, (m, col) in enumerate(zip(models_data, colors)):
        vals = [
            m["domains"]["dubai"]["mIoU"],
            m["domains"]["landcover"]["mIoU"],
            m["domains"]["loveda"]["mIoU"],
            m["macro_3domain_mIoU"],
        ]
        bars = axes[0].bar(x + (idx - 1) * w, vals, width=w, label=m["short_label"], color=col, alpha=0.92)
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dom_labels)
    axes[0].set_ylim(0, 0.88)
    axes[0].set_ylabel("Test mIoU")
    axes[0].set_title("1. Test mIoU по 3 географическим доменам")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Per-Class IoU on Primary Benchmark (Dubai Test)
    xc = np.arange(len(class_names))
    for idx, (m, col) in enumerate(zip(models_data, colors)):
        vals = [m["domains"]["dubai"]["per_class"][c]["iou"] for c in class_names]
        axes[1].bar(xc + (idx - 1) * w, vals, width=w, label=m["short_label"], color=col, alpha=0.92)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(class_names, rotation=15)
    axes[1].set_ylim(0, 1.04)
    axes[1].set_ylabel("Dubai Test IoU")
    axes[1].set_title("2. Поклассовый IoU на основном тесте (Dubai Test)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Per-Class Mean IoU Averaged Across ALL 3 Domains (Dubai + Europe + Dense Urban)
    for idx, (m, col) in enumerate(zip(models_data, colors)):
        vals = [
            np.mean([
                m["domains"]["dubai"]["per_class"][c]["iou"],
                m["domains"]["landcover"]["per_class"][c]["iou"],
                m["domains"]["loveda"]["per_class"][c]["iou"],
            ])
            for c in class_names
        ]
        bars = axes[2].bar(xc + (idx - 1) * w, vals, width=w, label=m["short_label"], color=col, alpha=0.92)
        if idx == 2:
            for b in bars:
                h = b.get_height()
                axes[2].text(b.get_x() + b.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", fontsize=8, color="#047857", fontweight="bold")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(class_names, rotation=15)
    axes[2].set_ylim(0, 1.04)
    axes[2].set_ylabel("Mean IoU (3 Domains)")
    axes[2].set_title("3. Средний поклассовый IoU по всем 3 регионам мира")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Глубокое сравнение Топ-3 лучших моделей проекта: v1 (Dubai) vs v2 (Universal) vs v3 (Pro)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=185)
    plt.close(fig)


def plot_top3_confusion_matrices(
    models_data: List[Dict[str, Any]],
    class_names: List[str],
    out_path: Path,
) -> None:
    """Large crisp 1x3 row-normalized Confusion Matrices on Dubai Test for the Top-3 models."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    cmaps = ["Greys", "Blues", "Greens"]
    for ax, m, cmap in zip(axes, models_data, cmaps):
        cm = np.array(m["dubai_cm"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            ax=ax,
            annot_kws={"size": 10, "weight": "bold"},
        )
        d_m = m["domains"]["dubai"]
        ax.set_title(
            f"{m['short_label']}\nDubai Test mIoU={d_m['mIoU']:.4f} | Bldg IoU={d_m['per_class']['Building']['iou']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Предсказанный класс")
        if ax is axes[0]:
            ax.set_ylabel("Истинный класс")
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Сравнение матриц ошибок Топ-3 моделей (нормализация по строкам, Dubai Test)", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=185, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_top3_multidomain_gallery(
    loaded_models: List[Tuple[str, torch.nn.Module]],
    dubai_split: Dict[str, Any],
    lc_split: Dict[str, Any],
    lv_split: Dict[str, Any],
    stats_data: Dict[str, Any],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    idx_to_rgb: Dict[int, Tuple[int, int, int]],
    class_names: List[str],
    class_colors_hex: List[str],
    ignore_index: int,
    patch_size: int,
    device: torch.device,
    out_path: Path,
) -> None:
    """Visual 3-domain gallery (Dubai, LandCover.ai Europe, LoveDA Urban) comparing our Top-3 models side-by-side."""
    mean = np.array(stats_data["imagenet_rgb_mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(stats_data["imagenet_rgb_std"], dtype=np.float32).reshape(1, 1, 3)

    # Collect 1 representative test scene from each of the 3 domains (+ 1 dense building scene from LoveDA!)
    scenes: List[Tuple[str, np.ndarray, np.ndarray]] = []

    # 1. Dubai Test full tile
    d_rec = dubai_split["samples"]["test"][4]
    d_img = cv2.cvtColor(cv2.imread(d_rec["image_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    d_msk = encode_rgb_mask(
        cv2.cvtColor(cv2.imread(d_rec["mask_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
        rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False,
    )
    scenes.append(("1. Dubai Test (Пустынный мегаполис)", d_img, d_msk))

    # 2. LandCover.ai Test patch with buildings + roads + green woodland
    best_lc = None
    best_lc_score = -1
    for p in lc_split["cached_patches"]["test"][:60]:
        m = np.load(PROJECT_ROOT / p["msk_npy"])
        sc = int((m == 0).sum()) * 3 + int((m == 2).sum()) * 2 + int((m == 3).sum())
        if sc > best_lc_score:
            best_lc_score = sc
            best_lc = p
    if best_lc is not None:
        scenes.append((
            "2. LandCover.ai Test (Зелёная Европа)",
            np.load(PROJECT_ROOT / best_lc["img_npy"]),
            np.load(PROJECT_ROOT / best_lc["msk_npy"]),
        ))

    # 3 & 4. Two dense apartment-block test patches from LoveDA Urban Test
    lv_candidates = []
    for p in lv_split["cached_patches"]["test"]:
        m = np.load(PROJECT_ROOT / p["msk_npy"])
        bldg_px = int((m == 0).sum())
        road_px = int((m == 2).sum())
        if bldg_px > 25000 and road_px > 5000:
            lv_candidates.append((bldg_px + road_px, p))
    lv_candidates.sort(key=lambda x: -x[0])
    for rank_i, (_, lp) in enumerate(lv_candidates[:2], start=3):
        scenes.append((
            f"{rank_i}. LoveDA Urban Test (Многоэтажная застройка)",
            np.load(PROJECT_ROOT / lp["img_npy"]),
            np.load(PROJECT_ROOT / lp["msk_npy"]),
        ))

    n_rows = len(scenes)
    n_cols = 2 + len(loaded_models)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.05 * n_rows))

    for r_i, (row_title, img_rgb, gt_idx) in enumerate(scenes):
        axes[r_i, 0].imshow(img_rgb)
        axes[r_i, 0].set_ylabel(row_title, fontsize=9.5, fontweight="bold")
        if r_i == 0:
            axes[r_i, 0].set_title("Спутниковый снимок (RGB)", fontsize=10.5, fontweight="bold")
        axes[r_i, 0].set_xticks([])
        axes[r_i, 0].set_yticks([])

        axes[r_i, 1].imshow(decode_mask_to_rgb(gt_idx, idx_to_rgb))
        if r_i == 0:
            axes[r_i, 1].set_title("Истинная маска (GT)", fontsize=10.5, fontweight="bold")
        axes[r_i, 1].axis("off")

        for m_i, (m_title, model) in enumerate(loaded_models):
            pred = predict_full_tile_dl(model, img_rgb, mean, std, patch_size=patch_size, device=device, use_amp=True)
            pred_vis = pred.copy()
            pred_vis[gt_idx == ignore_index] = ignore_index
            blend = cv2.addWeighted(img_rgb, 0.45, decode_mask_to_rgb(pred_vis, idx_to_rgb), 0.55, 0)
            ax = axes[r_i, 2 + m_i]
            ax.imshow(blend)
            if r_i == 0:
                ax.set_title(m_title, fontsize=10.5, fontweight="bold")
            ax.axis("off")

    patches = [mpatches.Patch(color=chex, label=cname) for cname, chex in zip(class_names, class_colors_hex)]
    patches.append(mpatches.Patch(color="#9B9B9B", label="Ignored"))
    fig.legend(handles=patches, loc="upper center", ncol=6, fontsize=10.5, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle("Визуальное сравнение Топ-3 моделей на 3 разных типах городов и ландшафтов", fontsize=14, fontweight="bold", y=1.045)
    fig.tight_layout()
    fig.savefig(out_path, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))
    class_names, rgb_to_idx, idx_to_rgb = get_class_definitions(cfg)
    classes_cfg = cfg["data"]["classes"]
    class_colors_hex = [(classes_cfg[i] if i in classes_cfg else classes_cfg[str(i)])["hex"] for i in range(len(class_names))]
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])
    patch_size = int(cfg["data"]["patch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        dubai_split = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)
    with open(PROJECT_ROOT / "cache" / "landcover_split.json", "r", encoding="utf-8") as f:
        lc_split = json.load(f)
    with open(PROJECT_ROOT / "cache" / "loveda_split.json", "r", encoding="utf-8") as f:
        lv_split = json.load(f)

    reg = load_registry(PROJECT_ROOT / cfg["dl"]["registry_file"])
    v1_rec = reg["runs_by_hash"][reg["aliases"]["dl_resnet34_unet"]]
    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "universal_results.json", "r", encoding="utf-8") as f:
        v2_rec = json.load(f)
    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_results.json", "r", encoding="utf-8") as f:
        v3_rec = json.load(f)

    imnet_mean = stats_data["imagenet_rgb_mean"]
    imnet_std = stats_data["imagenet_rgb_std"]
    lc_test_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=6, shuffle=False, num_workers=0,
    )
    lv_test_loader = DataLoader(
        CachedPatchDataset(lv_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=6, shuffle=False, num_workers=0,
    )
    criterion = build_loss("ce_dice", num_classes=num_classes, ignore_index=ignore_index, device=str(device))

    specs = [
        ("dl_resnet34_unet", "v1: ResNet-34 (Dubai)", PROJECT_ROOT / v1_rec["checkpoint_path"]),
        ("dl_resnet34_universal", "v2: Universal (+LandCover)", PROJECT_ROOT / v2_rec["checkpoint_path"]),
        ("dl_resnet34_pro", "v3: Pro (+LoveDA Urban)", PROJECT_ROOT / v3_rec["checkpoint_path"]),
    ]

    models_data: List[Dict[str, Any]] = []
    loaded_models: List[Tuple[str, torch.nn.Module]] = []

    for key, short_label, ckpt_path in specs:
        print(f"Evaluating {short_label} across all 3 test domains ...", flush=True)
        m = build_model("resnet34_unet", num_classes=num_classes).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        loaded_models.append((short_label, m))

        d_m, d_cm, d_lat = evaluate_test_tiles_dl(
            m, dubai_split["samples"]["test"], stats_data, True, patch_size,
            rgb_to_idx, class_names, num_classes, ignore_index, device, True, save_preds_dir=None,
        )
        _, lc_m, _ = validate_epoch(m, lc_test_loader, criterion, device, num_classes, ignore_index, class_names, True)
        _, lv_m, _ = validate_epoch(m, lv_test_loader, criterion, device, num_classes, ignore_index, class_names, True)

        macro_3d = float(np.mean([d_m["mIoU"], lc_m["mIoU"], lv_m["mIoU"]]))
        macro_bldg_3d = float(np.mean([
            d_m["per_class"]["Building"]["iou"],
            lc_m["per_class"]["Building"]["iou"],
            lv_m["per_class"]["Building"]["iou"],
        ]))
        models_data.append(
            {
                "model_key": key,
                "short_label": short_label,
                "latency_ms": round(d_lat, 2),
                "macro_3domain_mIoU": round(macro_3d, 5),
                "macro_3domain_building_iou": round(macro_bldg_3d, 5),
                "dubai_cm": d_cm.tolist(),
                "domains": {
                    "dubai": d_m,
                    "landcover": lc_m,
                    "loveda": lv_m,
                },
            }
        )
        print(
            f"  {short_label:28s} | Dubai={d_m['mIoU']:.4f} | LC={lc_m['mIoU']:.4f} | "
            f"LoveDA={lv_m['mIoU']:.4f} | 3-Domain Mean={macro_3d:.4f} (Bldg Mean={macro_bldg_3d:.4f})",
            flush=True,
        )

    out_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "top3")
    eval_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "eval")

    p1 = out_dir / "01_top3_quantitative_3domains.png"
    p2 = out_dir / "02_top3_confusion_matrices.png"
    p3 = out_dir / "03_top3_multidomain_gallery.png"

    plot_top3_quantitative(models_data, class_names, p1)
    plot_top3_confusion_matrices(models_data, class_names, p2)
    plot_top3_multidomain_gallery(
        loaded_models, dubai_split, lc_split, lv_split, stats_data,
        rgb_to_idx, idx_to_rgb, class_names, class_colors_hex,
        ignore_index, patch_size, device, p3,
    )

    import shutil
    shutil.copy2(p1, eval_dir / "09_top3_quantitative_3domains.png")
    shutil.copy2(p2, eval_dir / "10_top3_confusion_matrices.png")
    shutil.copy2(p3, eval_dir / "11_top3_multidomain_gallery.png")

    out_json = PROJECT_ROOT / "cache" / "top3_comparison.json"
    out_json.write_text(json.dumps({"models": models_data}, indent=2), encoding="utf-8")
    print(f"\nSaved Top-3 charts to {out_dir} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
