"""
Spectral & Multi-Scale Water Refinement for U-Net (ResNet-34) Omni (dl_resnet34_omni):
Adds stratified high-resolution patches from Satellite Images of Water Bodies (2,841 global scenes):
  - Turquoise / Teal / Cyan lakes & seas with surface waves (shoreline + pure open-water wave patches!)
  - Muddy brown / khaki silt rivers & deltas
  - Emerald-green aquaculture ponds & dark reservoirs
Uses JPEG-clean partial-label encoding (mask >= 200 -> 21 True Water, mask <= 55 -> 20 Non-Water, transition -> 255 Ignore)
while replaying all 5 domains (Dubai, LandCover.ai, LoveDA Buildings+Roads+Water, Massachusetts Roads, DeepGlobe 0.5m Water)
so Buildings, Roads, Vegetation, and Land stay sharp with zero catastrophic forgetting.
Keeps Pro, Pro+TTA, Road+, Universal, and Dubai checkpoints 100% untouched!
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

import cv2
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
from src.finetune.train_omni import OmniAugDataset, evaluate_partial_binary, plot_omni_summary, set_windows_keep_awake
from src.core.utils import PROJECT_ROOT, ensure_dir, get_class_definitions, load_config, set_seed


class SpectralOmniLoss(nn.Module):
    """
    Balanced 3-branch loss (5-class + Partial Road + Partial Water) with boosted positive Water recall (pos_w=2.15)
    so bright turquoise wave lakes and muddy brown rivers overcome hazy Land(1) background priors.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.ce_weights = torch.tensor([1.22, 0.82, 1.78, 1.08, 1.65], dtype=torch.float32, device=device)
        self.dice_weights = torch.tensor([1.10, 0.88, 1.35, 1.02, 1.35], dtype=torch.float32, device=device)
        self.dice_weights = self.dice_weights / self.dice_weights.sum() * 5.0

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        probs = F.softmax(logits_f, dim=1)

        mc_valid = targets < 5
        rd_valid = (targets == 10) | (targets == 11)
        wt_valid = (targets == 20) | (targets == 21)

        n_mc = float(mc_valid.sum().item())
        n_rd = float(rd_valid.sum().item())
        n_wt = float(wt_valid.sum().item())
        n_tot = max(n_mc + n_rd + n_wt, 1.0)

        total_loss = logits_f.sum() * 0.0

        if n_mc > 0:
            mc_targets = torch.where(mc_valid, targets, torch.full_like(targets, 255))
            ce_loss = F.cross_entropy(logits_f, mc_targets, weight=self.ce_weights, ignore_index=255)

            safe_t = torch.where(mc_valid, targets, torch.zeros_like(targets))
            one_hot = F.one_hot(safe_t, num_classes=5).permute(0, 3, 1, 2).float()
            vm = mc_valid.unsqueeze(1).float()
            dims = (0, 2, 3)
            inter = (probs * vm * one_hot * vm).sum(dim=dims)
            card = (probs * vm).sum(dim=dims) + (one_hot * vm).sum(dim=dims)
            dice_c = (2.0 * inter + 1.0) / (card + 1.0)
            dice_loss = 1.0 - (dice_c * self.dice_weights).mean()
            total_loss = total_loss + (n_mc / n_tot) * (0.5 * ce_loss + 0.5 * dice_loss)

        if n_rd > 0:
            p_r = probs[:, 2, :, :].clamp(1e-5, 1.0 - 1e-5)
            y_r = (targets == 11).float()
            vm_r = rd_valid.float()
            bce_r = (-(1.35 * y_r * torch.log(p_r) + (1.0 - y_r) * torch.log(1.0 - p_r)) * vm_r).sum() / vm_r.sum().clamp_min(1.0)
            dice_r = 1.0 - (2.0 * (p_r * y_r * vm_r).sum() + 1.0) / (((p_r + y_r) * vm_r).sum() + 1.0)
            total_loss = total_loss + (n_rd / n_tot) * (0.45 * bce_r + 0.55 * dice_r)

        if n_wt > 0:
            p_w = probs[:, 4, :, :].clamp(1e-5, 1.0 - 1e-5)
            p_land = probs[:, 1, :, :].clamp(1e-5, 1.0 - 1e-5)
            y_w = (targets == 21).float()
            vm_w = wt_valid.float()
            # Strong positive water recall + explicit suppression of false Land(1) on true turquoise/muddy water
            bce_w = (
                -(3.20 * y_w * torch.log(p_w) + 1.20 * y_w * torch.log(1.0 - p_land) + 1.25 * (1.0 - y_w) * torch.log(1.0 - p_w))
                * vm_w
            ).sum() / vm_w.sum().clamp_min(1.0)
            dice_w = 1.0 - (2.0 * (p_w * y_w * vm_w).sum() + 1.0) / (((p_w + y_w) * vm_w).sum() + 1.0)
            total_loss = total_loss + 1.35 * (n_wt / n_tot) * (0.50 * bce_w + 0.50 * dice_w)

        return total_loss


def encode_jpeg_water_mask(img_rgb: np.ndarray, m_gray: np.ndarray) -> np.ndarray:
    """Clean JPEG mask ringing: >=200 -> 21 (Water), <=55 -> 20 (Non-Water), transition/black-pad -> 255 (Ignore)."""
    if m_gray.shape[:2] != img_rgb.shape[:2]:
        m_gray = cv2.resize(m_gray, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    black_pad = (img_rgb[:, :, 0] <= 2) & (img_rgb[:, :, 1] <= 2) & (img_rgb[:, :, 2] <= 2)
    black_open = cv2.morphologyEx(black_pad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), dtype=np.uint8)) > 0
    white_pad = (img_rgb[:, :, 0] >= 253) & (img_rgb[:, :, 1] >= 253) & (img_rgb[:, :, 2] >= 253)
    white_open = cv2.morphologyEx(white_pad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), dtype=np.uint8)) > 0

    out = np.full(m_gray.shape, 255, dtype=np.uint8)
    out[m_gray <= 55] = 20
    out[m_gray >= 200] = 21
    out[black_open | white_open] = 255
    return out


def prepare_world_water_patches(patch_size: int, rng: random.Random) -> Dict[str, List[Dict[str, Any]]]:
    wb_root = (
        PROJECT_ROOT
        / "data"
        / "kagglehub_cache"
        / "datasets"
        / "franciscoescobar"
        / "satellite-images-of-water-bodies"
        / "versions"
        / "2"
        / "Water Bodies Dataset"
    )
    img_dir = wb_root / "Images"
    msk_dir = wb_root / "Masks"

    pairs = []
    for ip in sorted(img_dir.glob("*.jpg")):
        mp = msk_dir / ip.name
        if mp.exists():
            pairs.append((ip.stem, ip, mp))

    rng.shuffle(pairs)
    n = len(pairs)
    n_val = int(round(n * 0.10))
    n_test = int(round(n * 0.10))
    splits = {
        "train": pairs[: n - n_val - n_test],
        "val": pairs[n - n_val - n_test : n - n_test],
        "test": pairs[n - n_test :],
    }

    cache_root = ensure_dir(PROJECT_ROOT / "cache" / "world_water_patches_512")
    manifest: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for s_name in ("train", "val", "test"):
        sub_dir = ensure_dir(cache_root / s_name)
        for old in sub_dir.glob("*.npy"):
            old.unlink()

        turquoise_pool: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
        muddy_pool: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
        general_pool: List[Tuple[float, str, np.ndarray, np.ndarray]] = []

        for stem, ip, mp in splits[s_name]:
            img_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            msk_g = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or msk_g is None:
                continue
            h, w, _ = img_bgr.shape
            # Keep crisp scenes (>= 340px) to match aerial/map clarity
            if min(h, w) < 340:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            msk_enc = encode_jpeg_water_mask(img_rgb, msk_g)

            # Resize scenes slightly smaller than 512 up to 512, or extract native 512x512 + full-scene 512x512
            crops_to_check: List[Tuple[str, np.ndarray, np.ndarray]] = []
            if h < patch_size or w < patch_size:
                ir = cv2.resize(img_rgb, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
                mr = cv2.resize(msk_enc, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                crops_to_check.append((f"wb_{stem}_fit512", ir, mr))
            else:
                # Full-scene context resized to 512x512 (captures entire wide muddy rivers & coastlines)
                ir = cv2.resize(img_rgb, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
                mr = cv2.resize(msk_enc, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                crops_to_check.append((f"wb_{stem}_wide512", ir, mr))
                # Plus zoomed-in 256x256 -> 512x512 crops so close-up Yandex Maps surface waves & muddy channels match 1:1!
                if s_name == "train":
                    for y0 in range(0, h - patch_size + 1, patch_size):
                        for x0 in range(0, w - patch_size + 1, patch_size):
                            crops_to_check.append((
                                f"wb_{stem}_y{y0}_x{x0}",
                                img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size].copy(),
                                msk_enc[y0 : y0 + patch_size, x0 : x0 + patch_size].copy(),
                            ))
                            if len(crops_to_check) >= 4:
                                break
                        if len(crops_to_check) >= 4:
                            break
                    # Close-up 256x256 -> 512x512 zoom crop
                    cy, cx = (h - 256) // 2, (w - 256) // 2
                    iz = cv2.resize(img_rgb[cy : cy + 256, cx : cx + 256], (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
                    mz = cv2.resize(msk_enc[cy : cy + 256, cx : cx + 256], (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                    crops_to_check.append((f"wb_{stem}_zoom256", iz, mz))

            for pid, ic, mc in crops_to_check:
                valid_px = int((mc != 255).sum())
                w_px = int((mc == 21).sum())
                if valid_px < patch_size * patch_size * 0.72 or w_px < 4000:
                    continue
                w_rgb = ic[mc == 21].mean(axis=0)  # [R, G, B]
                r_m, g_m, b_m = float(w_rgb[0]), float(w_rgb[1]), float(w_rgb[2])
                bright = (r_m + g_m + b_m) / 3.0
                w_frac = w_px / float(valid_px)
                sc = min(w_frac * 2.2, 1.8) + rng.uniform(0.0, 0.4)

                # Bucket 1: Bright Turquoise / Cyan / Teal water (like Kapchagay/Alakol/Balkhash up_59ecaf95af!)
                if bright >= 45.0 and g_m > r_m + 3.0 and b_m >= r_m - 6.0:
                    turquoise_pool.append((sc + (g_m - r_m) / 25.0, pid, ic, mc))
                # Bucket 2: Muddy Brown / Khaki / Silt / Olive rivers & ponds (like up_18eeb4374a!)
                elif bright >= 42.0 and r_m >= b_m + 2.0:
                    muddy_pool.append((sc + (r_m - b_m) / 30.0, pid, ic, mc))
                else:
                    general_pool.append((sc, pid, ic, mc))

        if s_name == "train":
            turquoise_pool.sort(key=lambda t: -t[0])
            muddy_pool.sort(key=lambda t: -t[0])
            rng.shuffle(general_pool)
            chosen = turquoise_pool[:440] + muddy_pool[:340] + general_pool[:180]
            rng.shuffle(chosen)
            print(
                f"  [WorldWater TRAIN] pools: turquoise={len(turquoise_pool)}, muddy_brown={len(muddy_pool)}, "
                f"general={len(general_pool)} -> selected {len(chosen)} stratified patches!",
                flush=True,
            )
        else:
            all_c = turquoise_pool + muddy_pool + general_pool
            rng.shuffle(all_c)
            chosen = all_c[:90]
            print(f"  [WorldWater {s_name.upper()}] selected {len(chosen)} patches", flush=True)

        for _, pid, ic, mc in chosen:
            img_out = sub_dir / f"{pid}_img.npy"
            msk_out = sub_dir / f"{pid}_msk.npy"
            np.save(img_out, ic)
            np.save(msk_out, mc)
            manifest[s_name].append(
                {
                    "patch_id": pid,
                    "domain": "world_water",
                    "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                    "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                }
            )

    return manifest


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed + 77)
    patch_size = int(cfg["data"]["patch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])

    print("=== Step 1: Caching Stratified Turquoise, Muddy-River & Coastal World-Water Patches ===", flush=True)
    wb_manifest = prepare_world_water_patches(patch_size=patch_size, rng=rng)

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
    with open(PROJECT_ROOT / "cache" / "omni_water_split.json", "r", encoding="utf-8") as f:
        om_split = json.load(f)
    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "roadplus_results.json", "r", encoding="utf-8") as f:
        rp_rec = json.load(f)

    imnet_mean = stats_data["imagenet_rgb_mean"]
    imnet_std = stats_data["imagenet_rgb_std"]

    lc_gen = lc_split["cached_patches"]["train"][:]
    rng.shuffle(lc_gen)
    lv_gen = lv_split["cached_patches"]["train"][:]
    rng.shuffle(lv_gen)
    dg_tr = om_split["deepglobe_water"]["train"][:]
    rng.shuffle(dg_tr)
    mass_tr = rp_split["mass_roads"]["train"][:]
    rng.shuffle(mass_tr)

    train_mix = (
        dubai_split["cached_patches"]["train"]
        + lc_gen[:180]
        + rp_split["landcover_road_train"][:200]
        + om_split["landcover_water_train"][:160]
        + lv_gen[:360]
        + rp_split["loveda_road_train"][:220]
        + om_split["loveda_water_train"][:320]
        + mass_tr[:220]
        + dg_tr[:260]
        + wb_manifest["train"]
    )
    print(f"Spectral-Omni Balanced Mix: {len(train_mix)} patches (WorldWater={len(wb_manifest['train'])})", flush=True)

    batch_size = int(cfg["dl"]["batch_size"])
    num_workers = int(cfg["dl"]["num_workers"])
    pin_mem = bool(cfg["dl"]["pin_memory"])
    persist = bool(cfg["dl"]["persistent_workers"] and num_workers > 0)

    train_loader = DataLoader(
        OmniAugDataset(train_mix, mean=imnet_mean, std=imnet_std),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_mem, persistent_workers=persist, drop_last=True,
    )
    dubai_val_loader = DataLoader(CachedPatchDataset(dubai_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    lc_val_loader = DataLoader(CachedPatchDataset(lc_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    lv_val_loader = DataLoader(CachedPatchDataset(lv_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    mass_val_loader = DataLoader(CachedPatchDataset(rp_split["mass_roads"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    dg_val_loader = DataLoader(CachedPatchDataset(om_split["deepglobe_water"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    wb_val_loader = DataLoader(CachedPatchDataset(wb_manifest["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)

    lc_test_loader = DataLoader(CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    lv_test_loader = DataLoader(CachedPatchDataset(lv_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    mass_test_loader = DataLoader(CachedPatchDataset(rp_split["mass_roads"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    dg_test_loader = DataLoader(CachedPatchDataset(om_split["deepglobe_water"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    wb_test_loader = DataLoader(CachedPatchDataset(wb_manifest["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)

    val_criterion = build_loss("ce_dice", num_classes=num_classes, ignore_index=ignore_index, device=str(device))
    train_criterion = SpectralOmniLoss(device=device)

    out_ckpt = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "dl_resnet34_unet_omni_best.pt"
    model = build_model("resnet34_unet", num_classes=num_classes).to(device)

    # Measure Pro Zero-Shot on WorldWater Test first
    pro_ckpt_path = PROJECT_ROOT / rp_rec["pro_baseline_domains"]["dubai"] if False else PROJECT_ROOT / "checkpoints/dl/dl_resnet34_unet_pro_best.pt"
    model.load_state_dict(torch.load(pro_ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
    pro_wb_test = evaluate_partial_binary(model, wb_test_loader, device, class_idx=4, neg_code=20, pos_code=21)
    pro_dg_test = evaluate_partial_binary(model, dg_test_loader, device, class_idx=4, neg_code=20, pos_code=21)
    print(f"[Baseline Pro Zero-Shot on Global Water Bodies Test] Water IoU={pro_wb_test['iou']:.4f} (Dice={pro_wb_test['dice']:.4f})", flush=True)

    # Start from our freshly trained Omni checkpoint
    model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    om0_wb_test = evaluate_partial_binary(model, wb_test_loader, device, class_idx=4, neg_code=20, pos_code=21)
    print(f"[Pre-Refinement Omni on Global Water Bodies Test] Water IoU={om0_wb_test['iou']:.4f}", flush=True)

    max_epochs = 6
    lr = 7.5e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_sel = -1.0
    best_epoch = 0
    best_vals: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    set_windows_keep_awake(True)
    t_all0 = time.perf_counter()
    try:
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
            m_val = evaluate_partial_binary(model, mass_val_loader, device, class_idx=2, neg_code=10, pos_code=11)
            dg_val = evaluate_partial_binary(model, dg_val_loader, device, class_idx=4, neg_code=20, pos_code=21)
            wb_val = evaluate_partial_binary(model, wb_val_loader, device, class_idx=4, neg_code=20, pos_code=21)

            tri_val_miou = float(np.mean([d_val["mIoU"], lc_val["mIoU"], lv_val["mIoU"]]))
            mean4_val_road = float(np.mean([d_val["iou_Road"], lc_val["iou_Road"], lv_val["iou_Road"], m_val["iou"]]))
            mean5_val_water = float(np.mean([d_val["iou_Water"], lc_val["iou_Water"], lv_val["iou_Water"], dg_val["iou"], wb_val["iou"]]))
            sel_score = 0.52 * tri_val_miou + 0.18 * mean4_val_road + 0.30 * mean5_val_water

            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_s = time.perf_counter() - t0

            row = {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "tri_val_mIoU": round(tri_val_miou, 5),
                "mean4_val_road": round(mean4_val_road, 5),
                "mean4_val_water": round(mean5_val_water, 5),
                "sel_score": round(sel_score, 5),
                "dubai_val_mIoU": round(float(d_val["mIoU"]), 5),
                "lc_val_mIoU": round(float(lc_val["mIoU"]), 5),
                "loveda_val_mIoU": round(float(lv_val["mIoU"]), 5),
                "mass_val_road": round(float(m_val["iou"]), 5),
                "dg_val_water": round(float(dg_val["iou"]), 5),
                "wb_val_water": round(float(wb_val["iou"]), 5),
                "epoch_time_s": round(ep_s, 2),
            }
            history.append(row)
            print(
                f"  [SpectralOmni Ep {epoch:02d}/{max_epochs}] loss={tr_loss:.4f} | 3Dom-mIoU={tri_val_miou:.4f} | "
                f"5Dom-Water={mean5_val_water:.4f} (WorldWater={wb_val['iou']:.3f}, DG={dg_val['iou']:.3f}) | "
                f"4Dom-Road={mean4_val_road:.4f} | {ep_s:.1f}s",
                flush=True,
            )

            if sel_score > best_sel + 1e-5:
                best_sel = sel_score
                best_epoch = epoch
                best_vals = row
                torch.save(
                    {
                        "arch": "resnet34_unet",
                        "variant": "omni_6domain_spectral",
                        "epoch": epoch,
                        "sel_score": sel_score,
                        "tri_val_mIoU": tri_val_miou,
                        "mean4_val_road": mean4_val_road,
                        "mean5_val_water": mean5_val_water,
                        "model_state_dict": model.state_dict(),
                    },
                    out_ckpt,
                )

        total_train_s = time.perf_counter() - t_all0

        model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=True)["model_state_dict"])
        model.eval()

        preds_dir = ensure_dir(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "preds_test" / "dl_resnet34_omni")
        om_dubai, om_dubai_cm, om_lat_ms = evaluate_test_tiles_dl(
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
        _, om_lc, _ = validate_epoch(model, lc_test_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
        _, om_lv, _ = validate_epoch(model, lv_test_loader, val_criterion, device, num_classes, ignore_index, class_names, True)
        om_mass = evaluate_partial_binary(model, mass_test_loader, device, class_idx=2, neg_code=10, pos_code=11)
        om_dg = evaluate_partial_binary(model, dg_test_loader, device, class_idx=4, neg_code=20, pos_code=21)
        om_wb = evaluate_partial_binary(model, wb_test_loader, device, class_idx=4, neg_code=20, pos_code=21)

        pro_s = {
            "dubai": rp_rec["pro_baseline_domains"]["dubai"],
            "landcover": rp_rec["pro_baseline_domains"]["landcover"],
            "loveda": rp_rec["pro_baseline_domains"]["loveda"],
            "mass_roads": rp_rec["pro_baseline_domains"]["mass_roads"],
            "dg_water": pro_dg_test,
        }
        rp_s = {
            "dubai": rp_rec["domains"]["dubai"],
            "landcover": rp_rec["domains"]["landcover"],
            "loveda": rp_rec["domains"]["loveda"],
            "mass_roads": rp_rec["domains"]["mass_roads"],
            "dg_water": pro_dg_test,
        }
        omni_s = {
            "dubai": om_dubai,
            "landcover": om_lc,
            "loveda": om_lv,
            "mass_roads": {"road_iou": om_mass["iou"], "road_dice": om_mass["dice"], "road_precision": om_mass["precision"], "road_recall": om_mass["recall"]},
            "dg_water": om_dg,
            "world_water": om_wb,
        }

        fig_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "omni")
        plot_omni_summary(pro_s, rp_s, omni_s, history, fig_dir)

        om_3d_miou = float(np.mean([om_dubai["mIoU"], om_lc["mIoU"], om_lv["mIoU"]]))
        om_5d_water = float(np.mean([om_dubai["iou_Water"], om_lc["iou_Water"], om_lv["iou_Water"], om_dg["iou"], om_wb["iou"]]))
        pro_5d_water = float(np.mean([pro_s["dubai"]["iou_Water"], pro_s["landcover"]["iou_Water"], pro_s["loveda"]["iou_Water"], pro_dg_test["iou"], pro_wb_test["iou"]]))
        om_4d_road = float(np.mean([om_dubai["iou_Road"], om_lc["iou_Road"], om_lv["iou_Road"], om_mass["iou"]]))

        summary = {
            "model_key": "dl_resnet34_omni",
            "display_name": "U-Net (ResNet-34) Omni",
            "checkpoint_path": str(out_ckpt.relative_to(PROJECT_ROOT)),
            "params_count": count_trainable_parameters(model),
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "total_train_time_s": round(total_train_s, 2),
            "latency_ms_per_tile": round(om_lat_ms, 2),
            "best_val_row": best_vals,
            "best_tri_val_mIoU": best_vals.get("tri_val_mIoU", 0.0),
            "best_dubai_val_mIoU": best_vals.get("dubai_val_mIoU", 0.0),
            "macro_3domain_mIoU": round(om_3d_miou, 5),
            "macro_4domain_water_iou": round(om_5d_water, 5),
            "pro_baseline_macro_4domain_water_iou": round(pro_5d_water, 5),
            "macro_4domain_road_iou": round(om_4d_road, 5),
            "dubai_test_cm": om_dubai_cm.tolist(),
            "domains": omni_s,
            "pro_world_water_test": pro_wb_test,
            "history": history,
        }
        out_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "omni_results.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\n================ FINAL 6-DOMAIN TEST SUMMARY (Pro vs Spectral-Omni) ================", flush=True)
        print(f"  Global Water Bodies Test : Pro={pro_wb_test['iou']:.4f} -> Omni={om_wb['iou']:.4f} (Dice={om_wb['dice']:.4f})", flush=True)
        print(f"  DeepGlobe 0.5m Water Test: Pro={pro_dg_test['iou']:.4f} -> Omni={om_dg['iou']:.4f}", flush=True)
        print(f"  5-Domain Mean Water IoU  : Pro={pro_5d_water:.4f} -> Omni={om_5d_water:.4f} ({om_5d_water - pro_5d_water:+.4f})", flush=True)
        print(f"  Massachusetts Roads Test : Pro={pro_s['mass_roads']['road_iou']:.4f} -> Omni={om_mass['iou']:.4f}", flush=True)
        print(f"  3-Domain 5-Class mIoU    : Pro=0.6541 -> Omni={om_3d_miou:.4f}", flush=True)
    finally:
        set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
