"""
Option 1 (No-retraining new inference model):
U-Net (ResNet-34) Pro + D4 Dihedral TTA + Hann-Window Overlap Blending + Validation-Only Road Prior Calibration.
Keeps U-Net (ResNet-34) Pro (dl_resnet34_pro) 100% untouched and saves the new model specification
to checkpoints/dl/pro_tta_results.json so both models can be compared fairly across all 3 domains and in app.py.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.models import build_model
from src.core.utils import (
    PROJECT_ROOT,
    encode_rgb_mask,
    get_class_definitions,
    load_config,
    metrics_from_confusion_matrix,
    set_seed,
    update_confusion_matrix,
)


def make_2d_blend_window(patch_size: int = 512) -> np.ndarray:
    """Smooth raised-cosine (Hann) 2D weight window so patch borders never break thin roads."""
    w1d = np.hanning(patch_size + 2)[1:-1].astype(np.float32)
    w1d = np.clip(w1d, 0.15, 1.0)
    w2d = np.outer(w1d, w1d)
    return w2d[np.newaxis, :, :]  # (1, H, W)


@torch.no_grad()
def forward_d4_tta_logits(
    model: torch.nn.Module,
    x: torch.Tensor,
    n_views: int = 8,
    use_amp: bool = True,
) -> torch.Tensor:
    """
    Exact pixel-aligned Dihedral D4 Test-Time Augmentation (zero interpolation blur):
      views 0..3: rot90 k = 0, 1, 2, 3
      views 4..7: horizontal flip + rot90 k = 0, 1, 2, 3
    Returns averaged probability tensor OR averaged logits tensor (B, C, H, W).
    Averaging log-probabilities / logits before softmax preserves sharp calibration for prior tuning.
    """
    amp_on = use_amp and x.device.type == "cuda"
    logits_sum = None

    for k in range(4):
        if k >= n_views:
            break
        xk = torch.rot90(x, k=k, dims=(2, 3)) if k > 0 else x
        with torch.amp.autocast("cuda", enabled=amp_on, dtype=torch.float16):
            out = model(xk).float()
        if k > 0:
            out = torch.rot90(out, k=-k, dims=(2, 3))
        logits_sum = out if logits_sum is None else (logits_sum + out)

    if n_views > 4:
        xf = torch.flip(x, dims=(3,))
        for k in range(4):
            if 4 + k >= n_views:
                break
            xk = torch.rot90(xf, k=k, dims=(2, 3)) if k > 0 else xf
            with torch.amp.autocast("cuda", enabled=amp_on, dtype=torch.float16):
                out = model(xk).float()
            if k > 0:
                out = torch.rot90(out, k=-k, dims=(2, 3))
            out = torch.flip(out, dims=(3,))
            logits_sum = logits_sum + out

    return logits_sum / float(min(n_views, 8))


@torch.no_grad()
def predict_full_tile_logits_tta(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    patch_size: int,
    device: torch.device,
    n_views: int = 8,
    stride: int = 256,
    use_amp: bool = True,
    batch_size: int = 6,
) -> np.ndarray:
    """Overlap-tiled (stride=256) Hann-window blended D4-TTA logits (C, H, W) for full aerial tiles."""
    model.eval()
    h, w, _ = img_rgb.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        work = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        work = img_rgb

    hp, wp, _ = work.shape
    ys = sorted(set(list(range(0, hp - patch_size + 1, stride)) + [hp - patch_size]))
    xs = sorted(set(list(range(0, wp - patch_size + 1, stride)) + [wp - patch_size]))

    norm = (work.astype(np.float32) / 255.0 - mean) / std
    coords: List[Tuple[int, int]] = []
    patches: List[np.ndarray] = []
    for y0 in ys:
        for x0 in xs:
            coords.append((y0, x0))
            patches.append(norm[y0 : y0 + patch_size, x0 : x0 + patch_size].transpose(2, 0, 1))

    win = make_2d_blend_window(patch_size)
    num_classes = 5
    logit_acc = np.zeros((num_classes, hp, wp), dtype=np.float32)
    weight_acc = np.zeros((1, hp, wp), dtype=np.float32)

    for start in range(0, len(patches), batch_size):
        b_np = np.stack(patches[start : start + batch_size], axis=0)
        b_t = torch.from_numpy(np.ascontiguousarray(b_np)).to(device, non_blocking=True)
        b_logits = forward_d4_tta_logits(model, b_t, n_views=n_views, use_amp=use_amp).cpu().numpy()
        for idx_in_b, (y0, x0) in enumerate(coords[start : start + batch_size]):
            logit_acc[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += b_logits[idx_in_b] * win
            weight_acc[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += win

    avg_logits = logit_acc / np.maximum(weight_acc, 1e-6)
    return avg_logits[:, :h, :w]


@torch.no_grad()
def collect_tile_logits_and_gt(
    model: torch.nn.Module,
    samples: List[Dict[str, Any]],
    mean: np.ndarray,
    std: np.ndarray,
    patch_size: int,
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    ignore_index: int,
    device: torch.device,
    n_views: int = 8,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in samples:
        img_bgr = cv2.imread(s["image_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_bgr = cv2.imread(s["mask_path"], cv2.IMREAD_COLOR)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        gt = encode_rgb_mask(mask_rgb, rgb_to_idx=rgb_to_idx, ignore_index=ignore_index)
        logits = predict_full_tile_logits_tta(
            model, img_rgb, mean, std, patch_size=patch_size, device=device, n_views=n_views, stride=256
        )
        pairs.append((logits.astype(np.float16), gt))
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0 / max(len(samples), 1)
    return pairs, latency_ms


@torch.no_grad()
def collect_loader_logits_and_gt(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_views: int = 8,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    model.eval()
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        b_logits = forward_d4_tta_logits(model, imgs, n_views=n_views, use_amp=True).cpu().numpy().astype(np.float16)
        b_gt = masks.numpy().astype(np.uint8)
        for i in range(b_logits.shape[0]):
            pairs.append((b_logits[i], b_gt[i]))
    return pairs


def eval_pairs_with_road_boost(
    pairs: List[Tuple[np.ndarray, np.ndarray]],
    road_boost: float,
    class_names: List[str],
    num_classes: int = 5,
    ignore_index: int = 255,
    road_idx: int = 2,
) -> Tuple[Dict[str, Any], np.ndarray]:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    bias = np.zeros((num_classes, 1, 1), dtype=np.float32)
    bias[road_idx, 0, 0] = float(road_boost)
    for logits_fp16, gt in pairs:
        adj = logits_fp16.astype(np.float32) + bias
        pred = np.argmax(adj, axis=0).astype(np.uint8)
        cm = update_confusion_matrix(cm, pred, gt, num_classes=num_classes, ignore_index=ignore_index)
    return metrics_from_confusion_matrix(cm, class_names), cm


def main() -> None:
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))
    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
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
    with open(PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_results.json", "r", encoding="utf-8") as f:
        pro_rec = json.load(f)

    mean_arr = np.array(stats_data["imagenet_rgb_mean"], dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(stats_data["imagenet_rgb_std"], dtype=np.float32).reshape(1, 1, 3)
    imnet_mean = stats_data["imagenet_rgb_mean"]
    imnet_std = stats_data["imagenet_rgb_std"]

    ckpt_path = PROJECT_ROOT / pro_rec["checkpoint_path"]
    model = build_model("resnet34_unet", num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
    model.eval()

    # Load baseline v3 Pro metrics from cache/top3_comparison.json for exact comparison
    with open(PROJECT_ROOT / "cache" / "top3_comparison.json", "r", encoding="utf-8") as f:
        top3_base = json.load(f)["models"]
    v3_base = next(m for m in top3_base if m["model_key"] == "dl_resnet34_pro")

    print("=== STEP 1: Collecting D4 (8-view) + Overlap Logits on VALIDATION Splits ===", flush=True)
    lc_val_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=8, shuffle=False, num_workers=0,
    )
    lv_val_loader = DataLoader(
        CachedPatchDataset(lv_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=8, shuffle=False, num_workers=0,
    )

    dubai_val_pairs, _ = collect_tile_logits_and_gt(
        model, dubai_split["samples"]["val"], mean_arr, std_arr, patch_size, rgb_to_idx, ignore_index, device, n_views=8
    )
    lc_val_pairs = collect_loader_logits_and_gt(model, lc_val_loader, device, n_views=8)
    lv_val_pairs = collect_loader_logits_and_gt(model, lv_val_loader, device, n_views=8)

    # Also measure single-view baseline on Validation for clean Val delta
    dubai_val_1v, _ = collect_tile_logits_and_gt(
        model, dubai_split["samples"]["val"], mean_arr, std_arr, patch_size, rgb_to_idx, ignore_index, device, n_views=1
    )
    lc_val_1v = collect_loader_logits_and_gt(model, lc_val_loader, device, n_views=1)
    lv_val_1v = collect_loader_logits_and_gt(model, lv_val_loader, device, n_views=1)
    dv1, _ = eval_pairs_with_road_boost(dubai_val_1v, 0.0, class_names)
    lcv1, _ = eval_pairs_with_road_boost(lc_val_1v, 0.0, class_names)
    lvv1, _ = eval_pairs_with_road_boost(lv_val_1v, 0.0, class_names)
    print(
        f"  [Val 1-view overlap] 3-Dom mIoU={np.mean([dv1['mIoU'], lcv1['mIoU'], lvv1['mIoU']]):.4f} | "
        f"Road IoU: Dubai={dv1['iou_Road']:.4f}, LC={lcv1['iou_Road']:.4f}, LoveDA={lvv1['iou_Road']:.4f}"
    )

    print("\n=== STEP 2: Tuning Road Prior Boost STRICTLY on Validation (3-Domain Val mIoU) ===", flush=True)
    candidates = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
    best_boost = 0.0
    best_val_score = -1.0
    val_sweep_records = []

    for boost in candidates:
        dv, _ = eval_pairs_with_road_boost(dubai_val_pairs, boost, class_names)
        lcv, _ = eval_pairs_with_road_boost(lc_val_pairs, boost, class_names)
        lvv, _ = eval_pairs_with_road_boost(lv_val_pairs, boost, class_names)
        mean_val_miou = float(np.mean([dv["mIoU"], lcv["mIoU"], lvv["mIoU"]]))
        mean_val_road = float(np.mean([dv["iou_Road"], lcv["iou_Road"], lvv["iou_Road"]]))
        # Objective on validation: maximize 3-domain Val mIoU (with tiny tie-break toward Road IoU only if mIoU doesn't drop)
        score = mean_val_miou + 0.05 * mean_val_road
        val_sweep_records.append({
            "road_logit_boost": boost,
            "val_3domain_mIoU": round(mean_val_miou, 5),
            "val_3domain_road_iou": round(mean_val_road, 5),
            "val_dubai_mIoU": round(dv["mIoU"], 5),
            "val_dubai_road": round(dv["iou_Road"], 5),
            "val_lc_road": round(lcv["iou_Road"], 5),
            "val_loveda_road": round(lvv["iou_Road"], 5),
        })
        print(
            f"  boost={boost:+.2f} | Val 3-Dom mIoU={mean_val_miou:.5f} | Val 3-Dom Road={mean_val_road:.5f} "
            f"(Dubai Road={dv['iou_Road']:.4f}, LC Road={lcv['iou_Road']:.4f}, LoveDA Road={lvv['iou_Road']:.4f})"
        )
        if score > best_val_score:
            best_val_score = score
            best_boost = boost

    print(f"\n--> Selected strictly on Validation: road_logit_boost = {best_boost:+.2f}", flush=True)

    print("\n=== STEP 3: Final Evaluation on Untouched TEST Splits (Dubai, LandCover, LoveDA) ===", flush=True)
    lc_test_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=8, shuffle=False, num_workers=0,
    )
    lv_test_loader = DataLoader(
        CachedPatchDataset(lv_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=8, shuffle=False, num_workers=0,
    )

    dubai_test_pairs, dubai_tta_latency = collect_tile_logits_and_gt(
        model, dubai_split["samples"]["test"], mean_arr, std_arr, patch_size, rgb_to_idx, ignore_index, device, n_views=8
    )
    lc_test_pairs = collect_loader_logits_and_gt(model, lc_test_loader, device, n_views=8)
    lv_test_pairs = collect_loader_logits_and_gt(model, lv_test_loader, device, n_views=8)

    # Pure D4-TTA + Hann Overlap (boost = 0.0)
    dt_pure, _ = eval_pairs_with_road_boost(dubai_test_pairs, 0.0, class_names)
    lct_pure, _ = eval_pairs_with_road_boost(lc_test_pairs, 0.0, class_names)
    lvt_pure, _ = eval_pairs_with_road_boost(lv_test_pairs, 0.0, class_names)

    # D4-TTA + Hann Overlap + Validation-chosen Road Prior Boost
    dt_cal, dt_cm = eval_pairs_with_road_boost(dubai_test_pairs, best_boost, class_names)
    lct_cal, _ = eval_pairs_with_road_boost(lc_test_pairs, best_boost, class_names)
    lvt_cal, _ = eval_pairs_with_road_boost(lv_test_pairs, best_boost, class_names)

    # Also grab Dubai Val mIoU of the chosen config for results.csv consistency
    dv_chosen, _ = eval_pairs_with_road_boost(dubai_val_pairs, best_boost, class_names)

    b_d = v3_base["domains"]["dubai"]
    b_lc = v3_base["domains"]["landcover"]
    b_lv = v3_base["domains"]["loveda"]

    print("\n================ COMPARISON ON UNTOUCHED TEST SPLITS ================")
    print(f"1) Baseline U-Net (ResNet-34) Pro (untouched):")
    print(f"   Dubai   : mIoU={b_d['mIoU']:.4f} | Road={b_d['iou_Road']:.4f} | Bldg={b_d['iou_Building']:.4f}")
    print(f"   LandCov : mIoU={b_lc['mIoU']:.4f} | Road={b_lc['iou_Road']:.4f} | Bldg={b_lc['iou_Building']:.4f}")
    print(f"   LoveDA  : mIoU={b_lv['mIoU']:.4f} | Road={b_lv['iou_Road']:.4f} | Bldg={b_lv['iou_Building']:.4f}")
    base_3d_miou = np.mean([b_d["mIoU"], b_lc["mIoU"], b_lv["mIoU"]])
    base_3d_road = np.mean([b_d["iou_Road"], b_lc["iou_Road"], b_lv["iou_Road"]])
    print(f"   3-DOM   : mIoU={base_3d_miou:.4f} | Road Mean={base_3d_road:.4f}")

    print(f"\n2) Pure D4-TTA (8 views + Hann overlap, boost=0.0):")
    pure_3d_miou = np.mean([dt_pure["mIoU"], lct_pure["mIoU"], lvt_pure["mIoU"]])
    pure_3d_road = np.mean([dt_pure["iou_Road"], lct_pure["iou_Road"], lvt_pure["iou_Road"]])
    print(f"   Dubai   : mIoU={dt_pure['mIoU']:.4f} | Road={dt_pure['iou_Road']:.4f} | Bldg={dt_pure['iou_Building']:.4f}")
    print(f"   LandCov : mIoU={lct_pure['mIoU']:.4f} | Road={lct_pure['iou_Road']:.4f} | Bldg={lct_pure['iou_Building']:.4f}")
    print(f"   LoveDA  : mIoU={lvt_pure['mIoU']:.4f} | Road={lvt_pure['iou_Road']:.4f} | Bldg={lvt_pure['iou_Building']:.4f}")
    print(f"   3-DOM   : mIoU={pure_3d_miou:.4f} ({pure_3d_miou - base_3d_miou:+.4f}) | Road Mean={pure_3d_road:.4f} ({pure_3d_road - base_3d_road:+.4f})")

    print(f"\n3) D4-TTA + Val-Calibrated Road Prior (boost={best_boost:+.2f}):")
    cal_3d_miou = np.mean([dt_cal["mIoU"], lct_cal["mIoU"], lvt_cal["mIoU"]])
    cal_3d_road = np.mean([dt_cal["iou_Road"], lct_cal["iou_Road"], lvt_cal["iou_Road"]])
    print(f"   Dubai   : mIoU={dt_cal['mIoU']:.4f} | Road={dt_cal['iou_Road']:.4f} ({dt_cal['iou_Road'] - b_d['iou_Road']:+.4f}) | Bldg={dt_cal['iou_Building']:.4f}")
    print(f"   LandCov : mIoU={lct_cal['mIoU']:.4f} | Road={lct_cal['iou_Road']:.4f} ({lct_cal['iou_Road'] - b_lc['iou_Road']:+.4f}) | Bldg={lct_cal['iou_Building']:.4f}")
    print(f"   LoveDA  : mIoU={lvt_cal['mIoU']:.4f} | Road={lvt_cal['iou_Road']:.4f} ({lvt_cal['iou_Road'] - b_lv['iou_Road']:+.4f}) | Bldg={lvt_cal['iou_Building']:.4f}")
    print(f"   3-DOM   : mIoU={cal_3d_miou:.4f} ({cal_3d_miou - base_3d_miou:+.4f}) | Road Mean={cal_3d_road:.4f} ({cal_3d_road - base_3d_road:+.4f}) | Latency={dubai_tta_latency:.1f} ms/tile")

    out_record = {
        "model_key": "dl_resnet34_pro_tta",
        "display_name": "U-Net (ResNet-34) Pro + TTA",
        "short_name": "ResNet34 Pro+TTA",
        "base_checkpoint_path": pro_rec["checkpoint_path"],
        "n_views": 8,
        "overlap_stride": 256,
        "hann_window": True,
        "road_logit_boost": best_boost,
        "val_sweep": val_sweep_records,
        "dubai_val_mIoU": float(dv_chosen["mIoU"]),
        "latency_ms_per_tile": round(dubai_tta_latency, 2),
        "macro_3domain_mIoU": round(float(cal_3d_miou), 5),
        "macro_3domain_road_iou": round(float(cal_3d_road), 5),
        "baseline_pro_macro_3domain_mIoU": round(float(base_3d_miou), 5),
        "baseline_pro_macro_3domain_road_iou": round(float(base_3d_road), 5),
        "dubai_test_cm": dt_cm.tolist(),
        "domains": {
            "dubai": dt_cal,
            "landcover": lct_cal,
            "loveda": lvt_cal,
        },
        "pure_tta_domains": {
            "dubai": dt_pure,
            "landcover": lct_pure,
            "loveda": lvt_pure,
        },
    }
    out_path = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "pro_tta_results.json"
    out_path.write_text(json.dumps(out_record, indent=2), encoding="utf-8")
    print(f"\nSaved Option 1 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
