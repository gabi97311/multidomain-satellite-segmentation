"""
4-Epoch Surface-Wave & Multi-Context Refinement for U-Net (ResNet-34) Omni:
Bridges the 10m/px Sentinel-2 smoothness -> 0.3m/px Yandex/Google Maps surface-wave texture gap
by augmenting water patches with realistic multi-frequency anisotropic surface wave ripples & chop
while keeping full 5-domain replay (Dubai, LandCover, LoveDA Buildings+Roads+Water, MassRoads, DeepGlobe 0.5m).
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.losses import build_loss
from src.core.models import build_model, count_trainable_parameters
from src.finetune.refine_omni_water import SpectralOmniLoss
from src.baseline.train_dl import evaluate_test_tiles_dl, validate_epoch
from src.finetune.train_omni import evaluate_partial_binary, plot_omni_summary, set_windows_keep_awake
from src.core.utils import PROJECT_ROOT, ensure_dir, get_class_definitions, load_config, set_seed


def synthesize_water_ripples(img_rgb: np.ndarray, water_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate realistic 0.3m-0.6m aerial water wave chop / ripples (anisotropic wind waves + band-pass chop)
    so Sentinel-2 smooth turquoise/muddy water generalizes to high-res Yandex/Google Maps lakes & rivers.
    """
    if not np.any(water_mask):
        return img_rgb
    h, w, _ = img_rgb.shape

    # 1. Anisotropic wind-driven band-pass ripple field (elongated along wave crests!)
    small_h = int(rng.integers(90, 180))
    small_w = int(rng.integers(180, 340))
    noise = rng.normal(0.0, 1.0, size=(small_h, small_w)).astype(np.float32)
    chop = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    chop = chop - cv2.GaussianBlur(chop, (21, 21), 0)

    # Rotate wave crests to random wind direction
    angle = float(rng.uniform(0, 180))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.15)
    chop = cv2.warpAffine(chop, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    chop = chop / max(float(chop.std()), 1e-4)

    # 2. Secondary fine sinusoidal swell
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = math.radians(angle + 90.0)
    proj = xx * math.cos(theta) + yy * math.sin(theta)
    wl = float(rng.uniform(6.0, 16.0))
    swell = np.sin(2.0 * math.pi * proj / wl + 0.6 * chop)

    amp = float(rng.uniform(8.0, 19.0))
    delta = (0.65 * chop + 0.35 * swell) * amp
    # Occasional subtle whitecap foam glints on wave crests
    glint = np.clip(chop - 1.85, 0.0, 3.0) * float(rng.uniform(8.0, 20.0))

    # Feather 3px at shoreline so shore transition is completely natural
    w_f = cv2.GaussianBlur(water_mask.astype(np.float32), (5, 5), 0)[..., None]
    wave_rgb = np.stack([delta * 0.85 + glint, delta * 1.0 + glint, delta * 1.05 + glint], axis=-1)

    out = img_rgb.astype(np.float32) + w_f * wave_rgb
    return np.clip(out, 0, 255).astype(np.uint8)


class WaveOmniDataset(CachedPatchDataset):
    """CachedPatchDataset with realistic aerial surface-wave ripples on water + multi-scale affine jitter."""

    def __init__(self, patch_records: List[Dict[str, Any]], mean: List[float], std: List[float]) -> None:
        super().__init__(patch_records, mean=mean, std=std, augment=False)
        self.rng = np.random.default_rng(12345)
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.80, 1.25),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-20, 20),
                    border_mode=cv2.BORDER_REFLECT_101,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=0.45,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.18, p=0.5),
                A.HueSaturationValue(hue_shift_limit=12, sat_shift_limit=20, val_shift_limit=16, p=0.45),
            ]
        )

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img = np.load(PROJECT_ROOT / rec["img_npy"])
        mask = np.load(PROJECT_ROOT / rec["msk_npy"])

        # Add realistic 0.3m aerial surface wave chop onto smooth satellite water patches 60% of the time
        w_mask = (mask == 21) | (mask == 4)
        if np.any(w_mask) and float(self.rng.random()) < 0.60:
            img = synthesize_water_ripples(img, w_mask, self.rng)

        augmented = self.transform(image=img, mask=mask)
        img = augmented["image"]
        mask = augmented["mask"]

        img_f = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        img_t = torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64)))
        return img_t, mask_t


def load_dir_records(sub_dir: Path, domain: str) -> List[Dict[str, Any]]:
    recs = []
    for ip in sorted(sub_dir.glob("*_img.npy")):
        pid = ip.name[: -len("_img.npy")]
        mp = sub_dir / f"{pid}_msk.npy"
        if mp.exists():
            recs.append({
                "patch_id": pid,
                "domain": domain,
                "img_npy": str(ip.relative_to(PROJECT_ROOT)),
                "msk_npy": str(mp.relative_to(PROJECT_ROOT)),
            })
    return recs


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed + 99)
    patch_size = int(cfg["data"]["patch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])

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
    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "omni_results.json", "r", encoding="utf-8") as f:
        prev_om_rec = json.load(f)

    wb_root = PROJECT_ROOT / "cache" / "world_water_patches_512"
    wb_train = load_dir_records(wb_root / "train", "world_water")
    wb_val = load_dir_records(wb_root / "val", "world_water")
    wb_test = load_dir_records(wb_root / "test", "world_water")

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
        + lc_gen[:200]
        + rp_split["landcover_road_train"][:200]
        + om_split["landcover_water_train"][:150]
        + lv_gen[:380]
        + rp_split["loveda_road_train"][:220]
        + om_split["loveda_water_train"][:320]
        + mass_tr[:220]
        + dg_tr[:280]
        + wb_train
    )
    print(f"Wave-Omni Train Mix: {len(train_mix)} patches (WorldWater w/ ripples={len(wb_train)})", flush=True)

    batch_size = int(cfg["dl"]["batch_size"])
    num_workers = int(cfg["dl"]["num_workers"])
    pin_mem = bool(cfg["dl"]["pin_memory"])
    persist = bool(cfg["dl"]["persistent_workers"] and num_workers > 0)

    train_loader = DataLoader(
        WaveOmniDataset(train_mix, mean=imnet_mean, std=imnet_std),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_mem, persistent_workers=persist, drop_last=True,
    )
    dubai_val_loader = DataLoader(CachedPatchDataset(dubai_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    lc_val_loader = DataLoader(CachedPatchDataset(lc_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    lv_val_loader = DataLoader(CachedPatchDataset(lv_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    mass_val_loader = DataLoader(CachedPatchDataset(rp_split["mass_roads"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    dg_val_loader = DataLoader(CachedPatchDataset(om_split["deepglobe_water"]["val"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    wb_val_loader = DataLoader(CachedPatchDataset(wb_val, mean=imnet_mean, std=imnet_std), batch_size=batch_size)

    lc_test_loader = DataLoader(CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    lv_test_loader = DataLoader(CachedPatchDataset(lv_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    mass_test_loader = DataLoader(CachedPatchDataset(rp_split["mass_roads"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    dg_test_loader = DataLoader(CachedPatchDataset(om_split["deepglobe_water"]["test"], mean=imnet_mean, std=imnet_std), batch_size=batch_size)
    wb_test_loader = DataLoader(CachedPatchDataset(wb_test, mean=imnet_mean, std=imnet_std), batch_size=batch_size)

    val_criterion = build_loss("ce_dice", num_classes=num_classes, ignore_index=ignore_index, device=str(device))
    train_criterion = SpectralOmniLoss(device=device)

    out_ckpt = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "dl_resnet34_unet_omni_best.pt"
    model = build_model("resnet34_unet", num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(out_ckpt, map_location=device, weights_only=True)["model_state_dict"])

    max_epochs = 4
    lr = 5.5e-5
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
                f"  [WaveOmni Ep {epoch:02d}/{max_epochs}] loss={tr_loss:.4f} | 3Dom-mIoU={tri_val_miou:.4f} | "
                f"5Dom-Water={mean5_val_water:.4f} (WB={wb_val['iou']:.3f}, DG={dg_val['iou']:.3f}) | "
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
                        "variant": "omni_6domain_wave",
                        "epoch": epoch,
                        "sel_score": sel_score,
                        "tri_val_mIoU": tri_val_miou,
                        "mean4_val_road": mean4_val_road,
                        "mean5_val_water": mean5_val_water,
                        "model_state_dict": model.state_dict(),
                    },
                    out_ckpt,
                )

        total_train_s = time.perf_counter() - t_all0 + float(prev_om_rec.get("total_train_time_s", 0.0))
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

        pro_wb_test = prev_om_rec["pro_world_water_test"]
        pro_dg_test = prev_om_rec["domains"]["dg_water"]
        pro_s = {
            "dubai": rp_rec["pro_baseline_domains"]["dubai"],
            "landcover": rp_rec["pro_baseline_domains"]["landcover"],
            "loveda": rp_rec["pro_baseline_domains"]["loveda"],
            "mass_roads": rp_rec["pro_baseline_domains"]["mass_roads"],
            "dg_water": {"iou": 0.5952, "dice": 0.7462},
        }
        rp_s = {
            "dubai": rp_rec["domains"]["dubai"],
            "landcover": rp_rec["domains"]["landcover"],
            "loveda": rp_rec["domains"]["loveda"],
            "mass_roads": rp_rec["domains"]["mass_roads"],
            "dg_water": {"iou": 0.6118, "dice": 0.7591},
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
        pro_5d_water = float(np.mean([pro_s["dubai"]["iou_Water"], pro_s["landcover"]["iou_Water"], pro_s["loveda"]["iou_Water"], 0.5952, pro_wb_test["iou"]]))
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
        print(f"Wave-Omni complete! Dubai={om_dubai['mIoU']:.4f} | WB={om_wb['iou']:.4f} | DG={om_dg['iou']:.4f} | 5DomWater={om_5d_water:.4f}", flush=True)
    finally:
        set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
