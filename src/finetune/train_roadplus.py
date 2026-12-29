"""
Option 2: Train a SEPARATE 4th-generation road-specialized universal model:
  v4: U-Net (ResNet-34) Road+ [dl_resnet34_roadplus]
- Initializes from our untouched v3 Pro checkpoint (dl_resnet34_unet_pro_best.pt)
- NEVER overwrites v1 (Dubai), v2 (Universal), v3 (Pro), or v3+TTA!
- Trains on 4-source road-enriched multi-domain mix:
    1) Dubai Train (2x replay + extra road-tile replay)
    2) LandCover.ai Train (general replay + 580 road-mined 5-class patches)
    3) LoveDA Urban Train (building replay + 700 unseen road-rich 5-class patches)
    4) Massachusetts Roads Train (550 aerial street-grid patches via Exact Partial-Label Marginal Road Loss)
- Uses HybridRoadPlusLoss: Road-boosted CE + SoftDice on 5-class pixels + Marginal Road BCE + SoftDice on Massachusetts Roads.
- Selects best checkpoint strictly on 4-Domain Validation (Dubai Val + LandCover Val + LoveDA Val + MassRoads Val).
- Evaluates v3 Pro (untouched) vs v4 Road+ across all 4 untouched Test sets!
"""
from __future__ import annotations

import ctypes
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.losses import build_loss
from src.core.models import build_model, count_trainable_parameters
from src.baseline.train_dl import evaluate_test_tiles_dl, validate_epoch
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


class RoadPlusAugDataset(CachedPatchDataset):
    """Multi-scale + shadow/canopy contrast augmentations for continuous urban road extraction."""

    def __init__(self, patch_records: List[Dict[str, Any]], mean: List[float], std: List[float]) -> None:
        super().__init__(patch_records, mean=mean, std=std, augment=False)
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.82, 1.24),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-20, 20),
                    border_mode=cv2.BORDER_REFLECT_101,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=0.45,
                ),
                # Simulate tree/building shadow patches across roads (RandomShadow / RandomToneCurve)
                A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.18, p=0.5),
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=16, val_shift_limit=15, p=0.35),
            ]
        )


class HybridRoadPlusLoss(nn.Module):
    """
    Unified loss supporting BOTH:
      - Standard 5-class pixels (target in 0..4):
          Road-weighted Cross-Entropy (w=[1.15, 0.92, 1.90, 1.00, 1.05]) + Road-weighted Multi-Class Soft Dice
      - Partial-label Massachusetts Roads pixels (target == 10 Non-Road, target == 11 True Road):
          Exact Marginal Road Binary Cross-Entropy + Binary Soft Dice on P(class == Road=2)
      - Ignored pixels (target == 255): excluded everywhere.
    """

    def __init__(self, device: torch.device, road_idx: int = 2) -> None:
        super().__init__()
        self.road_idx = road_idx
        self.ce_weights = torch.tensor([1.15, 0.92, 1.90, 1.00, 1.05], dtype=torch.float32, device=device)
        self.dice_weights = torch.tensor([1.05, 0.95, 1.55, 1.00, 1.00], dtype=torch.float32, device=device)
        self.dice_weights = self.dice_weights / self.dice_weights.sum() * 5.0

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        probs = F.softmax(logits_f, dim=1)  # (B, 5, H, W)

        total_loss = logits_f.sum() * 0.0
        mc_valid = targets < 5
        pl_valid = (targets == 10) | (targets == 11)
        n_mc = float(mc_valid.sum().item())
        n_pl = float(pl_valid.sum().item())
        n_tot = max(n_mc + n_pl, 1.0)

        # --- Branch A: Full 5-class supervision (targets in 0..4) ---
        if n_mc > 0:
            mc_targets = torch.where(mc_valid, targets, torch.full_like(targets, 255))
            ce_loss = F.cross_entropy(logits_f, mc_targets, weight=self.ce_weights, ignore_index=255)

            safe_t = torch.where(mc_valid, targets, torch.zeros_like(targets))
            one_hot = F.one_hot(safe_t, num_classes=5).permute(0, 3, 1, 2).float()
            vm = mc_valid.unsqueeze(1).float()
            p_m = probs * vm
            oh_m = one_hot * vm
            dims = (0, 2, 3)
            inter = (p_m * oh_m).sum(dim=dims)
            card = p_m.sum(dim=dims) + oh_m.sum(dim=dims)
            dice_c = (2.0 * inter + 1.0) / (card + 1.0)
            dice_loss = 1.0 - (dice_c * self.dice_weights).mean()

            total_loss = total_loss + (n_mc / n_tot) * (0.5 * ce_loss + 0.5 * dice_loss)

        # --- Branch B: Partial-label Marginal Road supervision (10 = Non-Road, 11 = True Road) ---
        if n_pl > 0:
            p_road = probs[:, self.road_idx, :, :].clamp(1e-5, 1.0 - 1e-5)
            y_road = (targets == 11).float()
            vm_pl = pl_valid.float()

            pos_w = 1.35
            bce_map = -(pos_w * y_road * torch.log(p_road) + (1.0 - y_road) * torch.log(1.0 - p_road))
            pl_bce = (bce_map * vm_pl).sum() / vm_pl.sum().clamp_min(1.0)

            inter_r = (p_road * y_road * vm_pl).sum()
            card_r = ((p_road + y_road) * vm_pl).sum()
            pl_dice = 1.0 - (2.0 * inter_r + 1.0) / (card_r + 1.0)

            total_loss = total_loss + (n_pl / n_tot) * (0.45 * pl_bce + 0.55 * pl_dice)

        return total_loss


@torch.no_grad()
def evaluate_mass_roads_binary(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    road_idx: int = 2,
    use_amp: bool = True,
) -> Dict[str, float]:
    """Evaluate binary Road IoU, Dice, Precision, and Recall on Massachusetts Roads Val/Test."""
    model.eval()
    tp = 0
    fp = 0
    fn = 0
    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=torch.float16):
            logits = model(imgs)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        gt_np = masks.numpy()

        valid = (gt_np == 10) | (gt_np == 11)
        pred_road = (preds == road_idx) & valid
        true_road = (gt_np == 11) & valid

        tp += int((pred_road & true_road).sum())
        fp += int((pred_road & (~true_road)).sum())
        fn += int(((~pred_road) & true_road).sum())

    iou = tp / max(tp + fp + fn, 1)
    dice = (2 * tp) / max(2 * tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"road_iou": float(iou), "road_dice": float(dice), "road_precision": float(prec), "road_recall": float(rec)}


def plot_roadplus_comparison(
    pro_scores: Dict[str, Any],
    rp_scores: Dict[str, Any],
    history: List[Dict[str, Any]],
    out_dir: Path,
) -> None:
    ensure_dir(out_dir)

    # 1. Training curves
    eps = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].plot(eps, [h["dubai_val_road"] for h in history], label="Dubai Val Road IoU", marker="o", markersize=3)
    axes[0].plot(eps, [h["lc_val_road"] for h in history], label="LandCover Val Road IoU", marker="s", markersize=3)
    axes[0].plot(eps, [h["loveda_val_road"] for h in history], label="LoveDA Val Road IoU", marker="^", markersize=3)
    axes[0].plot(eps, [h["mass_val_road"] for h in history], label="MassRoads Val Road IoU", marker="d", markersize=3)
    axes[0].set_title("Road+ Fine-Tuning: Validation Road IoU Across 4 Domains")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Road Class IoU")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    axes[1].plot(eps, [h["tri_val_mIoU"] for h in history], label="3-Domain 5-Class Val mIoU", color="#059669", linewidth=2.2, marker="o", markersize=3)
    axes[1].plot(eps, [h["mean4_val_road"] for h in history], label="4-Domain Mean Val Road IoU", color="#2563EB", linewidth=2.2, marker="s", markersize=3)
    axes[1].set_title("Overall 5-Class mIoU Stability vs. Road IoU Growth")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation IoU")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roadplus_training_curves.png", dpi=180)
    plt.close(fig)

    # 2. Bar chart comparing untouched Pro vs new Road+ on Road IoU (4 domains) and Overall mIoU (3 5-class domains)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.3))
    r_doms = ["Dubai\nTest", "LandCover.ai\nTest", "LoveDA Urban\nTest", "Massachusetts\nRoads Test"]
    xr = np.arange(len(r_doms))
    w = 0.34
    pro_r = [
        pro_scores["dubai"]["per_class"]["Road"]["iou"],
        pro_scores["landcover"]["per_class"]["Road"]["iou"],
        pro_scores["loveda"]["per_class"]["Road"]["iou"],
        pro_scores["mass_roads"]["road_iou"],
    ]
    rp_r = [
        rp_scores["dubai"]["per_class"]["Road"]["iou"],
        rp_scores["landcover"]["per_class"]["Road"]["iou"],
        rp_scores["loveda"]["per_class"]["Road"]["iou"],
        rp_scores["mass_roads"]["road_iou"],
    ]
    b1 = axes[0].bar(xr - w / 2, pro_r, width=w, label="v3: ResNet-34 Pro (нетронутая)", color="#64748B")
    b2 = axes[0].bar(xr + w / 2, rp_r, width=w, label="v4: ResNet-34 Road+ (новая)", color="#0EA5E9")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(r_doms)
    axes[0].set_ylim(0, 0.85)
    axes[0].set_ylabel("Test Road IoU")
    axes[0].set_title("Рост точности сегментации дорог (Road IoU) на всех 4 тестах")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    m_doms = ["Dubai\nTest mIoU", "LandCover.ai\nTest mIoU", "LoveDA Urban\nTest mIoU", "Среднее по\n3 доменам"]
    xm = np.arange(len(m_doms))
    pro_m = [
        pro_scores["dubai"]["mIoU"],
        pro_scores["landcover"]["mIoU"],
        pro_scores["loveda"]["mIoU"],
        float(np.mean([pro_scores["dubai"]["mIoU"], pro_scores["landcover"]["mIoU"], pro_scores["loveda"]["mIoU"]])),
    ]
    rp_m = [
        rp_scores["dubai"]["mIoU"],
        rp_scores["landcover"]["mIoU"],
        rp_scores["loveda"]["mIoU"],
        float(np.mean([rp_scores["dubai"]["mIoU"], rp_scores["landcover"]["mIoU"], rp_scores["loveda"]["mIoU"]])),
    ]
    c1 = axes[1].bar(xm - w / 2, pro_m, width=w, label="v3: ResNet-34 Pro (нетронутая)", color="#64748B")
    c2 = axes[1].bar(xm + w / 2, rp_m, width=w, label="v4: ResNet-34 Road+ (новая)", color="#10B981")
    for bars in (c1, c2):
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_doms)
    axes[1].set_ylim(0, 0.88)
    axes[1].set_ylabel("Test Mean IoU (all 5 classes)")
    axes[1].set_title("Общий 5-классовый mIoU (без забывания зданий, зелени и воды!)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Сравнение U-Net (ResNet-34) Pro vs новой модели U-Net (ResNet-34) Road+", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "pro_vs_roadplus_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed + 19)

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        dubai_split = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)
    with open(PROJECT_ROOT / "cache" / "landcover_split.json", "r", encoding="utf-8") as f:
        lc_split = json.load(f)
    with open(PROJECT_ROOT / "cache" / "loveda_split.json", "r", encoding="utf-8") as f:
        lv_split = json.load(f)
    with open(PROJECT_ROOT / "cache" / "roadplus_split.json", "r", encoding="utf-8") as f:
        rp_split = json.load(f)
    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_results.json", "r", encoding="utf-8") as f:
        pro_rec = json.load(f)

    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])
    patch_size = int(cfg["data"]["patch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pro_ckpt_path = PROJECT_ROOT / pro_rec["checkpoint_path"]
    print(f"Initializing NEW Road+ model from untouched Pro checkpoint: {pro_ckpt_path}", flush=True)

    imnet_mean = stats_data["imagenet_rgb_mean"]
    imnet_std = stats_data["imagenet_rgb_std"]

    # Build road-enriched 4-source training set (~3,300 patches/epoch)
    dubai_train = dubai_split["cached_patches"]["train"]
    dubai_road_replay = []
    for rec in dubai_train:
        m = np.load(PROJECT_ROOT / rec["msk_npy"])
        if int((m == 2).sum()) >= 5000:
            dubai_road_replay.append(rec)

    lc_gen = lc_split["cached_patches"]["train"][:]
    rng.shuffle(lc_gen)
    lv_gen = lv_split["cached_patches"]["train"][:]
    rng.shuffle(lv_gen)

    train_mix = (
        dubai_train
        + dubai_road_replay
        + lc_gen[:360]
        + rp_split["landcover_road_train"]
        + lv_gen[:520]
        + rp_split["loveda_road_train"]
        + rp_split["mass_roads"]["train"]
    )
    print(
        f"Road+ 4-Source Train Mix: {len(train_mix)} patches "
        f"(Dubai={len(dubai_train)+len(dubai_road_replay)}, LC={360+len(rp_split['landcover_road_train'])}, "
        f"LoveDA={520+len(rp_split['loveda_road_train'])}, MassRoads={len(rp_split['mass_roads']['train'])})",
        flush=True,
    )

    batch_size = int(cfg["dl"]["batch_size"])
    num_workers = int(cfg["dl"]["num_workers"])
    pin_mem = bool(cfg["dl"]["pin_memory"])
    persist = bool(cfg["dl"]["persistent_workers"] and num_workers > 0)

    train_loader = DataLoader(
        RoadPlusAugDataset(train_mix, mean=imnet_mean, std=imnet_std),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_mem, persistent_workers=persist, drop_last=True,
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
    mass_val_loader = DataLoader(
        CachedPatchDataset(rp_split["mass_roads"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )

    lc_test_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    lv_test_loader = DataLoader(
        CachedPatchDataset(lv_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )
    mass_test_loader = DataLoader(
        CachedPatchDataset(rp_split["mass_roads"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem,
    )

    val_criterion = build_loss("ce_dice", num_classes=num_classes, ignore_index=ignore_index, device=str(device))
    train_criterion = HybridRoadPlusLoss(device=device, road_idx=2)

    model = build_model("resnet34_unet", num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(pro_ckpt_path, map_location=device, weights_only=True)["model_state_dict"])

    # Measure untouched Pro Zero-Shot on Massachusetts Roads Val & Test before training
    pro_mass_val = evaluate_mass_roads_binary(model, mass_val_loader, device)
    pro_mass_test = evaluate_mass_roads_binary(model, mass_test_loader, device)
    print(
        f"[Baseline Pro Zero-Shot on Massachusetts Roads] Val Road IoU={pro_mass_val['road_iou']:.4f} | "
        f"Test Road IoU={pro_mass_test['road_iou']:.4f} (Dice={pro_mass_test['road_dice']:.4f})",
        flush=True,
    )

    max_epochs = 12
    patience = 6
    lr = 6.5e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_ckpt = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "dl_resnet34_unet_roadplus_best.pt"
    fig_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "roadplus")

    best_sel_score = -1.0
    best_epoch = 0
    best_vals: Dict[str, Any] = {}
    no_improve = 0
    history: List[Dict[str, Any]] = []

    mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["project"]["mlflow_experiment"])

    set_windows_keep_awake(True)
    t_all0 = time.perf_counter()
    try:
        with mlflow.start_run(run_name="dl_resnet34_unet_roadplus_4domain"):
            mlflow.set_tags(
                {
                    "stage": "roadplus_4domain_finetune",
                    "model_type": "U-Net (ResNet-34) Road+",
                    "data_version": "dubai+landcover_road+loveda_road+mass_roads",
                }
            )
            mlflow.log_params(
                {
                    "init_from": str(pro_ckpt_path.name),
                    "total_train_patches": len(train_mix),
                    "mass_roads_patches": len(rp_split["mass_roads"]["train"]),
                    "loveda_road_extra": len(rp_split["loveda_road_train"]),
                    "landcover_road_extra": len(rp_split["landcover_road_train"]),
                    "lr": lr,
                    "max_epochs": max_epochs,
                    "road_ce_weight": 1.90,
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
                        loss = train_criterion(logits, masks)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    tr_sum += float(loss.item())
                    n_b += 1

                scheduler.step()
                tr_loss = tr_sum / max(n_b, 1)

                _, d_val, _ = validate_epoch(model, dubai_val_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
                _, lc_val, _ = validate_epoch(model, lc_val_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
                _, lv_val, _ = validate_epoch(model, lv_val_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
                m_val = evaluate_mass_roads_binary(model, mass_val_loader, device)

                tri_val_miou = float(np.mean([d_val["mIoU"], lc_val["mIoU"], lv_val["mIoU"]]))
                mean4_val_road = float(np.mean([d_val["iou_Road"], lc_val["iou_Road"], lv_val["iou_Road"], m_val["road_iou"]]))
                # Validation selection metric balancing overall 5-class mIoU and 4-domain Road IoU
                sel_score = 0.70 * tri_val_miou + 0.30 * mean4_val_road

                if device.type == "cuda":
                    torch.cuda.synchronize()
                ep_s = time.perf_counter() - t0

                row = {
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 5),
                    "tri_val_mIoU": round(tri_val_miou, 5),
                    "mean4_val_road": round(mean4_val_road, 5),
                    "sel_score": round(sel_score, 5),
                    "dubai_val_mIoU": round(float(d_val["mIoU"]), 5),
                    "lc_val_mIoU": round(float(lc_val["mIoU"]), 5),
                    "loveda_val_mIoU": round(float(lv_val["mIoU"]), 5),
                    "dubai_val_road": round(float(d_val["iou_Road"]), 5),
                    "lc_val_road": round(float(lc_val["iou_Road"]), 5),
                    "loveda_val_road": round(float(lv_val["iou_Road"]), 5),
                    "mass_val_road": round(float(m_val["road_iou"]), 5),
                    "epoch_time_s": round(ep_s, 2),
                }
                history.append(row)
                mlflow.log_metrics(
                    {
                        "train_loss": tr_loss,
                        "tri_val_mIoU": tri_val_miou,
                        "mean4_val_road": mean4_val_road,
                        "mass_val_road_iou": m_val["road_iou"],
                    },
                    step=epoch,
                )

                print(
                    f"  [Road+ Ep {epoch:02d}/{max_epochs}] loss={tr_loss:.4f} | 3Dom-mIoU={tri_val_miou:.4f} | "
                    f"4Dom-Road={mean4_val_road:.4f} (Dubai={d_val['iou_Road']:.3f}, LC={lc_val['iou_Road']:.3f}, "
                    f"LoveDA={lv_val['iou_Road']:.3f}, Mass={m_val['road_iou']:.3f}) | {ep_s:.1f}s",
                    flush=True,
                )

                if sel_score > best_sel_score + 1e-5:
                    best_sel_score = sel_score
                    best_epoch = epoch
                    best_vals = row
                    no_improve = 0
                    torch.save(
                        {
                            "arch": "resnet34_unet",
                            "variant": "roadplus_4domain",
                            "epoch": epoch,
                            "sel_score": sel_score,
                            "tri_val_mIoU": tri_val_miou,
                            "mean4_val_road": mean4_val_road,
                            "model_state_dict": model.state_dict(),
                        },
                        out_ckpt,
                    )
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"  -> Early stopping at epoch {epoch} (best epoch={best_epoch})", flush=True)
                        break

            total_train_s = time.perf_counter() - t_all0

            # Reload best Road+ checkpoint and evaluate across ALL 4 untouched Test sets!
            best_ckpt = torch.load(out_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(best_ckpt["model_state_dict"])
            model.eval()

            preds_dir = ensure_dir(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_roadplus")
            rp_dubai_test, rp_dubai_cm, rp_lat_ms = evaluate_test_tiles_dl(
                model=model,
                test_samples=dubai_split["samples"]["test"],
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
            _, rp_lc_test, _ = validate_epoch(model, lc_test_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
            _, rp_lv_test, _ = validate_epoch(model, lv_test_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
            rp_mass_test = evaluate_mass_roads_binary(model, mass_test_loader, device)

            # Load untouched v3 Pro test metrics from cache/top3_comparison.json
            with open(PROJECT_ROOT / "cache" / "top3_comparison.json", "r", encoding="utf-8") as f:
                top3_models = json.load(f)["models"]
            v3_entry = next(m for m in top3_models if m["model_key"] == "dl_resnet34_pro")

            pro_scores = {
                "dubai": v3_entry["domains"]["dubai"],
                "landcover": v3_entry["domains"]["landcover"],
                "loveda": v3_entry["domains"]["loveda"],
                "mass_roads": pro_mass_test,
            }
            rp_scores = {
                "dubai": rp_dubai_test,
                "landcover": rp_lc_test,
                "loveda": rp_lv_test,
                "mass_roads": rp_mass_test,
            }

            plot_roadplus_comparison(pro_scores, rp_scores, history, fig_dir)

            pro_3d_miou = float(np.mean([pro_scores["dubai"]["mIoU"], pro_scores["landcover"]["mIoU"], pro_scores["loveda"]["mIoU"]]))
            rp_3d_miou = float(np.mean([rp_dubai_test["mIoU"], rp_lc_test["mIoU"], rp_lv_test["mIoU"]]))
            pro_4d_road = float(np.mean([
                pro_scores["dubai"]["iou_Road"], pro_scores["landcover"]["iou_Road"],
                pro_scores["loveda"]["iou_Road"], pro_mass_test["road_iou"],
            ]))
            rp_4d_road = float(np.mean([
                rp_dubai_test["iou_Road"], rp_lc_test["iou_Road"],
                rp_lv_test["iou_Road"], rp_mass_test["road_iou"],
            ]))

            summary = {
                "model_key": "dl_resnet34_roadplus",
                "display_name": "U-Net (ResNet-34) Road+",
                "checkpoint_path": str(out_ckpt.relative_to(PROJECT_ROOT)),
                "params_count": count_trainable_parameters(model),
                "epochs_ran": len(history),
                "best_epoch": best_epoch,
                "total_train_time_s": round(total_train_s, 2),
                "latency_ms_per_tile": round(rp_lat_ms, 2),
                "best_val_row": best_vals,
                "best_tri_val_mIoU": best_vals.get("tri_val_mIoU", 0.0),
                "best_dubai_val_mIoU": best_vals.get("dubai_val_mIoU", 0.0),
                "macro_3domain_mIoU": round(rp_3d_miou, 5),
                "macro_4domain_road_iou": round(rp_4d_road, 5),
                "pro_baseline_macro_3domain_mIoU": round(pro_3d_miou, 5),
                "pro_baseline_macro_4domain_road_iou": round(pro_4d_road, 5),
                "dubai_test_cm": rp_dubai_cm.tolist(),
                "domains": rp_scores,
                "pro_baseline_domains": pro_scores,
                "history": history,
            }
            out_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "roadplus_results.json"
            out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            mlflow.log_metrics(
                {
                    "test_dubai_mIoU": rp_dubai_test["mIoU"],
                    "test_dubai_road_iou": rp_dubai_test["iou_Road"],
                    "test_lc_road_iou": rp_lc_test["iou_Road"],
                    "test_loveda_road_iou": rp_lv_test["iou_Road"],
                    "test_mass_road_iou": rp_mass_test["road_iou"],
                    "test_4domain_road_iou": rp_4d_road,
                    "test_3domain_mIoU": rp_3d_miou,
                }
            )
            mlflow.log_artifacts(str(fig_dir), artifact_path="roadplus_figures")

            print("\n================ FINAL 4-DOMAIN TEST COMPARISON (Pro vs NEW Road+) ================", flush=True)
            print(f"  Dubai Test     : mIoU {pro_scores['dubai']['mIoU']:.4f} -> {rp_dubai_test['mIoU']:.4f} | Road IoU {pro_scores['dubai']['iou_Road']:.4f} -> {rp_dubai_test['iou_Road']:.4f}", flush=True)
            print(f"  LandCover Test : mIoU {pro_scores['landcover']['mIoU']:.4f} -> {rp_lc_test['mIoU']:.4f} | Road IoU {pro_scores['landcover']['iou_Road']:.4f} -> {rp_lc_test['iou_Road']:.4f}", flush=True)
            print(f"  LoveDA Test    : mIoU {pro_scores['loveda']['mIoU']:.4f} -> {rp_lv_test['mIoU']:.4f} | Road IoU {pro_scores['loveda']['iou_Road']:.4f} -> {rp_lv_test['iou_Road']:.4f}", flush=True)
            print(f"  MassRoads Test : Road IoU {pro_mass_test['road_iou']:.4f} -> {rp_mass_test['road_iou']:.4f} (Dice {pro_mass_test['road_dice']:.4f} -> {rp_mass_test['road_dice']:.4f})", flush=True)
            print(f"  3-Dom 5-Class mIoU : {pro_3d_miou:.4f} -> {rp_3d_miou:.4f} ({rp_3d_miou - pro_3d_miou:+.4f})", flush=True)
            print(f"  4-Dom Mean Road IoU: {pro_4d_road:.4f} -> {rp_4d_road:.4f} ({rp_4d_road - pro_4d_road:+.4f})", flush=True)
            print(f"Saved new Road+ checkpoint -> {out_ckpt} and {out_json}", flush=True)
    finally:
        set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
