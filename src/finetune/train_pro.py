"""
Step 3: Tri-Domain Joint Fine-Tuning -> U-Net (ResNet-34) Pro [Dubai + LandCover.ai + LoveDA Urban].
- Initializes from our current best model: dl_resnet34_unet_universal_best.pt (never overwrites Dubai-only or Universal!)
- Uses balanced tri-domain replay + multi-scale zoom augmentations (0.8x-1.25x) so buildings work across map zoom levels
- Selects best checkpoint by Tri-Domain mean Val mIoU: (Dubai Val + LandCover Val + LoveDA Urban Val) / 3
- Evaluates ALL THREE checkpoints (Dubai-Only, Universal, Pro) on ALL THREE untouched Test domains!
"""
from __future__ import annotations

import ctypes
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.losses import build_loss
from src.core.models import build_model, count_trainable_parameters
from src.baseline.train_dl import evaluate_test_tiles_dl, load_registry, validate_epoch
from src.core.utils import (
    PROJECT_ROOT,
    ensure_dir,
    get_class_definitions,
    load_config,
    set_seed,
)


def set_windows_keep_awake(enable: bool) -> None:
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState((ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS)
    except Exception:
        pass


class MultiScalePatchDataset(CachedPatchDataset):
    """Extends CachedPatchDataset with scale-jitter (0.8x-1.25x) so urban buildings generalize across map zooms."""

    def __init__(self, patch_records: List[Dict[str, Any]], mean: List[float], std: List[float]) -> None:
        super().__init__(patch_records, mean=mean, std=std, augment=False)
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.82, 1.22),
                    translate_percent=(-0.05, 0.05),
                    border_mode=cv2.BORDER_REFLECT_101,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=0.45,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.16, contrast_limit=0.16, p=0.5),
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=16, val_shift_limit=14, p=0.35),
            ]
        )


def plot_pro_curves(history: List[Dict[str, Any]], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    eps = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    axes[0].plot(eps, [h["train_loss"] for h in history], label="Tri-Domain Train Loss", marker="o", markersize=3)
    axes[0].plot(eps, [h["dubai_val_loss"] for h in history], label="Dubai Val Loss", marker="s", markersize=3)
    axes[0].plot(eps, [h["loveda_val_loss"] for h in history], label="LoveDA Urban Val Loss", marker="^", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CE + Dice Loss")
    axes[0].set_title("ResNet-34 Pro — Tri-Domain Losses")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(eps, [h["dubai_val_mIoU"] for h in history], label="Dubai Val mIoU", color="#2B6CB0", marker="o", markersize=3)
    axes[1].plot(eps, [h["lc_val_mIoU"] for h in history], label="LandCover.ai Val mIoU", color="#38A169", marker="s", markersize=3)
    axes[1].plot(eps, [h["loveda_val_mIoU"] for h in history], label="LoveDA Urban Val mIoU", color="#805AD5", marker="^", markersize=3)
    axes[1].plot(eps, [h["tri_val_mIoU"] for h in history], label="Tri-Domain Mean", color="#D69E2E", linewidth=2.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU")
    axes[1].set_title("Tri-Domain Validation mIoU (Zero Forgetting)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def plot_tridomain_comparison(
    scores_dubai_only: Dict[str, Dict[str, Any]],
    scores_universal: Dict[str, Dict[str, Any]],
    scores_pro: Dict[str, Dict[str, Any]],
    out_path: Path,
) -> None:
    """Compare all 3 ResNet-34 versions across Dubai Test, LandCover.ai Test, and LoveDA Urban Test."""
    ensure_dir(out_path.parent)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    domains = ["Dubai Test", "LandCover.ai Test", "LoveDA Urban Test"]
    d_keys = ["dubai", "landcover", "loveda"]
    x = np.arange(len(domains))
    w = 0.25

    v1 = [scores_dubai_only[k]["mIoU"] for k in d_keys]
    v2 = [scores_universal[k]["mIoU"] for k in d_keys]
    v3 = [scores_pro[k]["mIoU"] for k in d_keys]

    b1 = axes[0].bar(x - w, v1, width=w, label="v1: Dubai Only", color="#94A3B8")
    b2 = axes[0].bar(x, v2, width=w, label="v2: Universal (+LandCover)", color="#3B82F6")
    b3 = axes[0].bar(x + w, v3, width=w, label="v3: Pro (+LoveDA Urban)", color="#10B981")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(domains)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Test Mean IoU")
    axes[0].set_title("3-Generation Progression Across All 3 Geographic Domains")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Building IoU progression specifically across all 3 domains!
    bldg1 = [scores_dubai_only[k]["per_class"]["Building"]["iou"] for k in d_keys]
    bldg2 = [scores_universal[k]["per_class"]["Building"]["iou"] for k in d_keys]
    bldg3 = [scores_pro[k]["per_class"]["Building"]["iou"] for k in d_keys]

    c1 = axes[1].bar(x - w, bldg1, width=w, label="v1: Dubai Only", color="#94A3B8")
    c2 = axes[1].bar(x, bldg2, width=w, label="v2: Universal (+LandCover)", color="#3B82F6")
    c3 = axes[1].bar(x + w, bldg3, width=w, label="v3: Pro (+LoveDA Urban)", color="#8B5CF6")
    for bars in (c1, c2, c3):
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(domains)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Building Class Test IoU")
    axes[1].set_title("Building Segmentation IoU Gain Across All 3 Domains")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed)

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        dubai_split = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)
    with open(PROJECT_ROOT / "cache" / "landcover_split.json", "r", encoding="utf-8") as f:
        lc_split = json.load(f)
    with open(PROJECT_ROOT / "cache" / "loveda_split.json", "r", encoding="utf-8") as f:
        lv_split = json.load(f)

    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])
    patch_size = int(cfg["data"]["patch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Locate BOTH previous locked checkpoints so we compare all 3 fairly
    reg = load_registry(PROJECT_ROOT / cfg["dl"]["registry_file"])
    dubai_rec = reg["runs_by_hash"][reg["aliases"]["dl_resnet34_unet"]]
    dubai_ckpt_path = PROJECT_ROOT / dubai_rec["checkpoint_path"]

    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "universal_results.json", "r", encoding="utf-8") as f:
        univ_rec = json.load(f)
    univ_ckpt_path = PROJECT_ROOT / univ_rec["checkpoint_path"]

    print(f"Initializing Pro model from current best Universal checkpoint: {univ_ckpt_path}", flush=True)

    imnet_mean = stats_data["imagenet_rgb_mean"]
    imnet_std = stats_data["imagenet_rgb_std"]

    # Balanced Tri-Domain Train mix (~2,910 patches/epoch):
    #   Dubai 2x replay (810) + LandCover subsample (800) + LoveDA Urban (1,300)
    dubai_train = dubai_split["cached_patches"]["train"]
    lc_train_all = lc_split["cached_patches"]["train"][:]
    rng.shuffle(lc_train_all)
    lc_train = lc_train_all[:800]
    lv_train = lv_split["cached_patches"]["train"][:1300]
    tri_train = dubai_train * 2 + lc_train + lv_train
    print(
        f"Tri-Domain Train patches: {len(tri_train)} "
        f"(Dubai={len(dubai_train)*2}, LandCover={len(lc_train)}, LoveDA Urban={len(lv_train)})",
        flush=True,
    )

    batch_size = int(cfg["dl"]["batch_size"])
    num_workers = int(cfg["dl"]["num_workers"])
    pin_mem = bool(cfg["dl"]["pin_memory"])
    persist = bool(cfg["dl"]["persistent_workers"] and num_workers > 0)

    train_loader = DataLoader(
        MultiScalePatchDataset(tri_train, mean=imnet_mean, std=imnet_std),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
        drop_last=True,
    )
    dubai_val_loader = DataLoader(
        CachedPatchDataset(dubai_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persist,
    )
    lc_val_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persist,
    )
    lv_val_loader = DataLoader(
        CachedPatchDataset(lv_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persist,
    )
    lc_test_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    lv_test_loader = DataLoader(
        CachedPatchDataset(lv_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )

    criterion = build_loss("ce_dice", num_classes=num_classes, ignore_index=ignore_index, device=str(device))
    model = build_model("resnet34_unet", num_classes=num_classes).to(device)

    # Measure Zero-Shot baselines on LoveDA Urban Test for BOTH v1 (Dubai-only) and v2 (Universal)
    print("\n[Baseline] Evaluating v1 (Dubai-Only) and v2 (Universal) Zero-Shot on LoveDA Urban Test...", flush=True)
    model.load_state_dict(torch.load(dubai_ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
    _, v1_loveda_test, _ = validate_epoch(model, lv_test_loader, criterion, device, num_classes, ignore_index, class_names, True)

    model.load_state_dict(torch.load(univ_ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
    _, v2_loveda_test, _ = validate_epoch(model, lv_test_loader, criterion, device, num_classes, ignore_index, class_names, True)
    print(
        f"  LoveDA Urban Test Zero-Shot: v1 Dubai-Only mIoU={v1_loveda_test['mIoU']:.4f} (Bldg={v1_loveda_test['per_class']['Building']['iou']:.3f}) | "
        f"v2 Universal mIoU={v2_loveda_test['mIoU']:.4f} (Bldg={v2_loveda_test['per_class']['Building']['iou']:.3f})",
        flush=True,
    )

    # Fine-tune v3 Pro starting from v2 Universal weights (15 epochs, gentle LR=8e-5)
    max_epochs = 15
    patience = 6
    lr = 8e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_ckpt = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "dl_resnet34_unet_pro_best.pt"
    fig_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "pro")

    best_tri = -1.0
    best_epoch = 0
    best_vals: Dict[str, Any] = {}
    no_improve = 0
    history: List[Dict[str, Any]] = []

    mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["project"]["mlflow_experiment"])

    set_windows_keep_awake(True)
    t_all0 = time.perf_counter()
    try:
        with mlflow.start_run(run_name="dl_resnet34_unet_pro_tridomain"):
            mlflow.set_tags(
                {
                    "stage": "tridomain_pro_finetune",
                    "model_type": "U-Net (ResNet-34) Pro",
                    "data_version": "dubai_v1+landcover_2k+loveda_urban",
                }
            )
            mlflow.log_params(
                {
                    "init_from": str(univ_ckpt_path.name),
                    "dubai_replay_patches": len(dubai_train) * 2,
                    "landcover_train_patches": len(lc_train),
                    "loveda_train_patches": len(lv_train),
                    "lr": lr,
                    "max_epochs": max_epochs,
                    "multiscale_aug": "0.82-1.22 + wide512",
                }
            )

            for epoch in range(1, max_epochs + 1):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                model.train()
                tr_sum, n_b = 0.0, 0
                for imgs, masks in train_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    masks = masks.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        logits = model(imgs)
                        loss = criterion(logits, masks)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    tr_sum += float(loss.item())
                    n_b += 1

                tr_loss = tr_sum / max(n_b, 1)
                d_loss, d_val, _ = validate_epoch(model, dubai_val_loader, criterion, device, num_classes, ignore_index, class_names, True)
                l_loss, l_val, _ = validate_epoch(model, lc_val_loader, criterion, device, num_classes, ignore_index, class_names, True)
                v_loss, v_val, _ = validate_epoch(model, lv_val_loader, criterion, device, num_classes, ignore_index, class_names, True)

                cur_lr = float(optimizer.param_groups[0]["lr"])
                scheduler.step()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                ep_s = time.perf_counter() - t0

                tri_miou = (d_val["mIoU"] + l_val["mIoU"] + v_val["mIoU"]) / 3.0
                improved = tri_miou > best_tri
                if improved:
                    best_tri = tri_miou
                    best_epoch = epoch
                    best_vals = {"dubai": d_val, "landcover": l_val, "loveda": v_val}
                    no_improve = 0
                    torch.save(
                        {
                            "arch": "resnet34_unet",
                            "epoch": epoch,
                            "best_tri_val_mIoU": best_tri,
                            "dubai_val_mIoU": d_val["mIoU"],
                            "landcover_val_mIoU": l_val["mIoU"],
                            "loveda_val_mIoU": v_val["mIoU"],
                            "model_state_dict": model.state_dict(),
                        },
                        out_ckpt,
                    )
                else:
                    no_improve += 1

                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": round(tr_loss, 5),
                        "dubai_val_loss": round(d_loss, 5),
                        "lc_val_loss": round(l_loss, 5),
                        "loveda_val_loss": round(v_loss, 5),
                        "dubai_val_mIoU": round(d_val["mIoU"], 5),
                        "lc_val_mIoU": round(l_val["mIoU"], 5),
                        "loveda_val_mIoU": round(v_val["mIoU"], 5),
                        "tri_val_mIoU": round(tri_miou, 5),
                        "lr": cur_lr,
                        "epoch_time_s": round(ep_s, 2),
                    }
                )
                mlflow.log_metrics(
                    {
                        "train_loss": tr_loss,
                        "dubai_val_mIoU": d_val["mIoU"],
                        "lc_val_mIoU": l_val["mIoU"],
                        "loveda_val_mIoU": v_val["mIoU"],
                        "tri_val_mIoU": tri_miou,
                    },
                    step=epoch,
                )

                mark = " *" if improved else ""
                print(
                    f"  Ep {epoch:02d}/{max_epochs:02d} | tr={tr_loss:.4f} | Dubai={d_val['mIoU']:.4f} | "
                    f"LC={l_val['mIoU']:.4f} | LoveDA={v_val['mIoU']:.4f} | Tri={tri_miou:.4f} | {ep_s:.1f}s{mark}",
                    flush=True,
                )
                if no_improve >= patience:
                    print(f"  [Early Stopping] Best ep={best_epoch}.", flush=True)
                    break

            # Evaluate best v3 Pro checkpoint across ALL 3 untouched Test domains
            model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=True)["model_state_dict"])
            pro_dubai_test, _, pro_lat_ms = evaluate_test_tiles_dl(
                model, dubai_split["samples"]["test"], stats_data, True, patch_size,
                rgb_to_idx, class_names, num_classes, ignore_index, device, True, save_preds_dir=None,
            )
            _, pro_lc_test, _ = validate_epoch(model, lc_test_loader, criterion, device, num_classes, ignore_index, class_names, True)
            _, pro_lv_test, _ = validate_epoch(model, lv_test_loader, criterion, device, num_classes, ignore_index, class_names, True)

            total_s = time.perf_counter() - t_all0

            scores_v1 = {
                "dubai": dubai_rec["test_metrics"],
                "landcover": univ_rec["dubai_only_baseline"]["landcover_test_zeroshot_metrics"],
                "loveda": v1_loveda_test,
            }
            scores_v2 = {
                "dubai": univ_rec["universal_dubai_test_metrics"],
                "landcover": univ_rec["universal_landcover_test_metrics"],
                "loveda": v2_loveda_test,
            }
            scores_v3 = {
                "dubai": pro_dubai_test,
                "landcover": pro_lc_test,
                "loveda": pro_lv_test,
            }

            plot_pro_curves(history, fig_dir / "pro_training_curves.png")
            plot_tridomain_comparison(scores_v1, scores_v2, scores_v3, fig_dir / "tridomain_comparison.png")

            mlflow.log_metrics(
                {
                    "pro_dubai_test_mIoU": pro_dubai_test["mIoU"],
                    "pro_landcover_test_mIoU": pro_lc_test["mIoU"],
                    "pro_loveda_test_mIoU": pro_lv_test["mIoU"],
                    "pro_loveda_building_iou": pro_lv_test["per_class"]["Building"]["iou"],
                    "total_train_time_s": total_s,
                }
            )
            mlflow.log_artifacts(str(fig_dir), artifact_path="pro")

            payload = {
                "model_key": "dl_resnet34_pro",
                "display_name": "U-Net (ResNet-34) Pro [Dubai + LandCover + LoveDA]",
                "short_name": "U-Net (ResNet-34) Pro",
                "arch": "resnet34_unet",
                "checkpoint_path": str(out_ckpt.relative_to(PROJECT_ROOT)),
                "params_count": count_trainable_parameters(model),
                "best_epoch": best_epoch,
                "epochs_ran": len(history),
                "total_train_time_s": round(total_s, 1),
                "dubai_latency_ms_per_tile": round(pro_lat_ms, 2),
                "best_tri_val_mIoU": round(best_tri, 5),
                "best_dubai_val_mIoU": round(best_vals["dubai"]["mIoU"], 5),
                "best_landcover_val_mIoU": round(best_vals["landcover"]["mIoU"], 5),
                "best_loveda_val_mIoU": round(best_vals["loveda"]["mIoU"], 5),
                "comparison_3gen": {
                    "v1_dubai_only": {
                        "dubai_mIoU": round(scores_v1["dubai"]["mIoU"], 5),
                        "dubai_bldg": round(scores_v1["dubai"]["per_class"]["Building"]["iou"], 5),
                        "landcover_mIoU": round(scores_v1["landcover"]["mIoU"], 5),
                        "landcover_bldg": round(scores_v1["landcover"]["per_class"]["Building"]["iou"], 5),
                        "loveda_mIoU": round(scores_v1["loveda"]["mIoU"], 5),
                        "loveda_bldg": round(scores_v1["loveda"]["per_class"]["Building"]["iou"], 5),
                    },
                    "v2_universal": {
                        "dubai_mIoU": round(scores_v2["dubai"]["mIoU"], 5),
                        "dubai_bldg": round(scores_v2["dubai"]["per_class"]["Building"]["iou"], 5),
                        "landcover_mIoU": round(scores_v2["landcover"]["mIoU"], 5),
                        "landcover_bldg": round(scores_v2["landcover"]["per_class"]["Building"]["iou"], 5),
                        "loveda_mIoU": round(scores_v2["loveda"]["mIoU"], 5),
                        "loveda_bldg": round(scores_v2["loveda"]["per_class"]["Building"]["iou"], 5),
                    },
                    "v3_pro": {
                        "dubai_mIoU": round(scores_v3["dubai"]["mIoU"], 5),
                        "dubai_bldg": round(scores_v3["dubai"]["per_class"]["Building"]["iou"], 5),
                        "landcover_mIoU": round(scores_v3["landcover"]["mIoU"], 5),
                        "landcover_bldg": round(scores_v3["landcover"]["per_class"]["Building"]["iou"], 5),
                        "loveda_mIoU": round(scores_v3["loveda"]["mIoU"], 5),
                        "loveda_bldg": round(scores_v3["loveda"]["per_class"]["Building"]["iou"], 5),
                    },
                },
                "pro_dubai_test_metrics": pro_dubai_test,
                "pro_landcover_test_metrics": pro_lc_test,
                "pro_loveda_test_metrics": pro_lv_test,
                "history": history,
            }
            out_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_results.json"
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            print("\n=== TRI-DOMAIN PRO (v3) FINAL 3-GENERATION COMPARISON ===", flush=True)
            print(f"  Time: {total_s/60:.1f} min (best ep={best_epoch}/{len(history)})", flush=True)
            print(f"  Dubai Test mIoU       : v1={scores_v1['dubai']['mIoU']:.4f} | v2={scores_v2['dubai']['mIoU']:.4f} | v3={pro_dubai_test['mIoU']:.4f}", flush=True)
            print(f"  LandCover Test mIoU   : v1={scores_v1['landcover']['mIoU']:.4f} | v2={scores_v2['landcover']['mIoU']:.4f} | v3={pro_lc_test['mIoU']:.4f}", flush=True)
            print(f"  LoveDA Urban Test mIoU: v1={scores_v1['loveda']['mIoU']:.4f} | v2={scores_v2['loveda']['mIoU']:.4f} | v3={pro_lv_test['mIoU']:.4f}", flush=True)
            print(f"  LoveDA Building IoU   : v1={scores_v1['loveda']['per_class']['Building']['iou']:.4f} | v2={scores_v2['loveda']['per_class']['Building']['iou']:.4f} | v3={pro_lv_test['per_class']['Building']['iou']:.4f}", flush=True)
    finally:
        set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
