"""
Prepare road-focused 512x512 cached .npy patches for Option 2 (U-Net ResNet-34 Road+):
  1. Massachusetts Roads (train/val/test):
     - Train masks use partial-label encoding: 11 = True Road, 10 = Non-Road (>2px from centerline), 255 = Ignore (white border or 2px curb transition).
     - Val/Test masks use exact evaluation encoding: 11 = True Road, 10 = Non-Road, 255 = White Border only.
  2. Unseen LoveDA Road-Rich Train tiles (5-class human labels via LOVEDA_TO_DUBAI_LUT, native 512x512 + wide 1024->512).
  3. Road-Mined LandCover.ai Train patches (strictly from the 29 Train parent maps in cache/landcover_split.json -> zero Val/Test leakage!).
Saves manifest to cache/roadplus_split.json.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.finetune.prep_landcover import read_tiff_rgb_and_mask
from src.finetune.prep_loveda import LOVEDA_TO_DUBAI_LUT
from src.core.utils import PROJECT_ROOT, ensure_dir, load_config, set_seed


def encode_mass_mask(img_rgb: np.ndarray, msk_u8: np.ndarray, add_curb_buffer: bool) -> np.ndarray:
    """
    Encode Massachusetts Roads binary mask into partial-label codes:
      11  = True Road
      10  = Confirmed Non-Road
      255 = White orthophoto padding (and 2px curb buffer during training so 7px centerlines don't shrink wide highways)
    """
    white_pad = (img_rgb[:, :, 0] >= 253) & (img_rgb[:, :, 1] >= 253) & (img_rgb[:, :, 2] >= 253)
    # Only treat contiguous white regions as border pad (avoid masking tiny white cars/roofs)
    white_open = cv2.morphologyEx(white_pad.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), dtype=np.uint8)) > 0

    road_bin = msk_u8 > 127
    out = np.full(msk_u8.shape, 10, dtype=np.uint8)
    if add_curb_buffer:
        dil = cv2.dilate(road_bin.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        curb = dil & (~road_bin)
        out[curb] = 255
    out[road_bin] = 11
    out[white_open] = 255
    return out


def prep_massachusetts_patches(
    patch_size: int,
    rng: random.Random,
    cache_root: Path,
) -> Dict[str, List[Dict[str, Any]]]:
    mass_root = PROJECT_ROOT / "data" / "mass_roads"
    targets = {"train": 550, "val": 80, "test": 120}
    out_manifest: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for s_name in ("train", "val", "test"):
        sub_dir = ensure_dir(cache_root / f"mass_{s_name}")
        for old in sub_dir.glob("*.npy"):
            old.unlink()

        img_dir = mass_root / s_name / "images"
        msk_dir = mass_root / s_name / "masks"
        candidates: List[Tuple[float, str, np.ndarray, np.ndarray]] = []

        for ip in sorted(img_dir.glob("*.jpg")):
            mp = msk_dir / f"{ip.stem}.png"
            if not mp.exists():
                continue
            img_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            msk_u8 = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or msk_u8 is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            msk_enc = encode_mass_mask(img_rgb, msk_u8, add_curb_buffer=(s_name == "train"))
            h, w = msk_enc.shape

            step = 480 if s_name == "train" else patch_size
            for y0 in range(0, h - patch_size + 1, step):
                for x0 in range(0, w - patch_size + 1, step):
                    i_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    m_p = msk_enc[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    valid_frac = float((m_p != 255).mean())
                    road_px = int((m_p == 11).sum())
                    if valid_frac < 0.75 or road_px < (1200 if s_name == "train" else 400):
                        continue
                    sc = min(road_px / 12000.0, 2.5) + rng.uniform(0.0, 0.4)
                    candidates.append((sc, f"{ip.stem}_y{y0}_x{x0}", i_p.copy(), m_p.copy()))

            # For Train: also add 1.45x zoomed-in street crop (352->512) to bridge 1m/px -> 0.65m/px Google Maps scale
            if s_name == "train" and h >= 1024 and w >= 1024 and rng.random() < 0.7:
                crop_s = 352
                cy = rng.randint(0, h - crop_s)
                cx = rng.randint(0, w - crop_s)
                ic = cv2.resize(img_rgb[cy : cy + crop_s, cx : cx + crop_s], (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
                mc = cv2.resize(msk_enc[cy : cy + crop_s, cx : cx + crop_s], (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                road_px = int((mc == 11).sum())
                if float((mc != 255).mean()) >= 0.80 and road_px >= 1800:
                    sc = min(road_px / 14000.0, 2.5) + 0.3 + rng.uniform(0.0, 0.3)
                    candidates.append((sc, f"{ip.stem}_zoom512", ic, mc))

        if s_name == "train":
            candidates.sort(key=lambda t: -t[0])
            pool = candidates[: min(len(candidates), int(targets[s_name] * 1.35))]
            rng.shuffle(pool)
            chosen = pool[: targets[s_name]]
        else:
            rng.shuffle(candidates)
            chosen = candidates[: targets[s_name]]

        for _, pid, i_p, m_p in chosen:
            img_out = sub_dir / f"{pid}_img.npy"
            msk_out = sub_dir / f"{pid}_msk.npy"
            np.save(img_out, i_p)
            np.save(msk_out, m_p)
            out_manifest[s_name].append(
                {
                    "patch_id": pid,
                    "domain": "mass_roads",
                    "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                    "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                }
            )
        print(f"  [MassRoads {s_name.upper()}] cached {len(out_manifest[s_name])} patches (from {len(candidates)} candidates)", flush=True)
    return out_manifest


def prep_loveda_road_extra_patches(
    patch_size: int,
    rng: random.Random,
    cache_root: Path,
    target: int = 700,
) -> List[Dict[str, Any]]:
    sub_dir = ensure_dir(cache_root / "loveda_road_train")
    for old in sub_dir.glob("*.npy"):
        old.unlink()

    img_dir = PROJECT_ROOT / "data" / "loveda_roads_extra" / "images"
    msk_dir = PROJECT_ROOT / "data" / "loveda_roads_extra" / "masks"
    candidates: List[Tuple[float, str, np.ndarray, np.ndarray]] = []

    for ip in sorted(img_dir.glob("*.png")):
        mp = msk_dir / ip.name
        if not mp.exists():
            continue
        img_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        msk_raw = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if img_bgr is None or msk_raw is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if msk_raw.ndim == 3:
            msk_raw = msk_raw[:, :, 0]
        msk_idx = LOVEDA_TO_DUBAI_LUT[msk_raw.astype(np.uint8)]
        h, w = msk_idx.shape

        for y0 in range(0, h - patch_size + 1, patch_size):
            for x0 in range(0, w - patch_size + 1, patch_size):
                i_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
                m_p = msk_idx[y0 : y0 + patch_size, x0 : x0 + patch_size]
                valid = m_p[m_p < 5]
                if valid.size < patch_size * patch_size * 0.72:
                    continue
                cnts = np.bincount(valid, minlength=5)
                road_px = int(cnts[2])
                if road_px < 6500:  # >= 2.5% road pixels in patch
                    continue
                sc = min(road_px / 18000.0, 3.0) + min(int(cnts[0]) / 30000.0, 1.2) + rng.uniform(0.0, 0.35)
                candidates.append((sc, f"{ip.stem}_y{y0}_x{x0}", i_p.copy(), m_p.copy()))

        if h >= 1024 and w >= 1024:
            i_w = cv2.resize(img_rgb, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
            m_w = cv2.resize(msk_idx, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
            valid = m_w[m_w < 5]
            if valid.size >= patch_size * patch_size * 0.72:
                cnts = np.bincount(valid, minlength=5)
                road_px = int(cnts[2])
                if road_px >= 6500:
                    sc = min(road_px / 18000.0, 3.0) + 0.4 + rng.uniform(0.0, 0.3)
                    candidates.append((sc, f"{ip.stem}_wide512", i_w, m_w))

    candidates.sort(key=lambda t: -t[0])
    pool = candidates[: min(len(candidates), int(target * 1.3))]
    rng.shuffle(pool)
    chosen = pool[:target]

    out = []
    for _, pid, i_p, m_p in chosen:
        img_out = sub_dir / f"{pid}_img.npy"
        msk_out = sub_dir / f"{pid}_msk.npy"
        np.save(img_out, i_p)
        np.save(msk_out, m_p)
        out.append(
            {
                "patch_id": pid,
                "domain": "loveda_road_extra",
                "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
            }
        )
    print(f"  [LoveDA Road Extra TRAIN] cached {len(out)} 5-class road-rich patches (from {len(candidates)} candidates)", flush=True)
    return out


def mine_landcover_train_roads(
    patch_size: int,
    rng: random.Random,
    cache_root: Path,
    target: int = 580,
) -> List[Dict[str, Any]]:
    """Mine road-rich 512x512 patches STRICTLY from the 29 Train parent maps of LandCover.ai."""
    sub_dir = ensure_dir(cache_root / "landcover_road_train")
    for old in sub_dir.glob("*.npy"):
        old.unlink()

    with open(PROJECT_ROOT / "cache" / "landcover_split.json", "r", encoding="utf-8") as f:
        lc_split = json.load(f)
    with open(PROJECT_ROOT / "cache" / "landcover_info.json", "r", encoding="utf-8") as f:
        lc_info = json.load(f)

    train_maps = lc_split["parent_maps"]["train"]
    img_dir = Path(lc_info["images_dir"])
    msk_dir = Path(lc_info["masks_dir"])

    candidates: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
    stride = 384  # overlapping scan to center directly on road intersections & corridors

    for idx, m_name in enumerate(train_maps, start=1):
        ip = img_dir / f"{m_name}.tif"
        mp = msk_dir / f"{m_name}.tif"
        if not ip.exists() or not mp.exists():
            continue
        img_rgb, mask_idx = read_tiff_rgb_and_mask(ip, mp)
        h, w = mask_idx.shape
        per_map: List[Tuple[float, str, np.ndarray, np.ndarray]] = []

        for y0 in range(0, h - patch_size + 1, stride):
            for x0 in range(0, w - patch_size + 1, stride):
                m_p = mask_idx[y0 : y0 + patch_size, x0 : x0 + patch_size]
                road_px = int((m_p == 2).sum())
                if road_px < 9500:  # >= 3.6% true road pixels
                    continue
                i_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
                if float((i_p.max(axis=-1) == 0).mean()) > 0.10:
                    continue
                valid = m_p[m_p < 5]
                if valid.size < patch_size * patch_size * 0.92:
                    continue
                cnts = np.bincount(valid, minlength=5)
                sc = min(road_px / 20000.0, 3.0) + (0.6 if cnts[0] >= 1000 else 0.0) + (0.4 if cnts[3] >= 2000 else 0.0) + rng.uniform(0.0, 0.3)
                per_map.append((sc, f"lcr_{m_name}_y{y0}_x{x0}", i_p.copy(), m_p.copy()))

        per_map.sort(key=lambda t: -t[0])
        candidates.extend(per_map[:32])
        if idx % 10 == 0 or idx == len(train_maps):
            print(f"  [LandCover Road Mine] scanned {idx}/{len(train_maps)} train maps ({len(candidates)} road-rich patches)", flush=True)

    candidates.sort(key=lambda t: -t[0])
    pool = candidates[: min(len(candidates), int(target * 1.25))]
    rng.shuffle(pool)
    chosen = pool[:target]

    out = []
    for _, pid, i_p, m_p in chosen:
        img_out = sub_dir / f"{pid}_img.npy"
        msk_out = sub_dir / f"{pid}_msk.npy"
        np.save(img_out, i_p)
        np.save(msk_out, m_p)
        out.append(
            {
                "patch_id": pid,
                "domain": "landcover_road_extra",
                "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
            }
        )
    print(f"  [LandCover Road Extra TRAIN] cached {len(out)} 5-class road-rich patches", flush=True)
    return out


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed + 7)
    patch_size = int(cfg["data"]["patch_size"])

    cache_root = ensure_dir(PROJECT_ROOT / "cache" / "roadplus_patches_512")
    print("=== Preparing Road+ Multi-Source 512x512 Patch Cache ===", flush=True)
    mass_manifest = prep_massachusetts_patches(patch_size=patch_size, rng=rng, cache_root=cache_root)
    lv_road_train = prep_loveda_road_extra_patches(patch_size=patch_size, rng=rng, cache_root=cache_root, target=700)
    lc_road_train = mine_landcover_train_roads(patch_size=patch_size, rng=rng, cache_root=cache_root, target=580)

    summary = {
        "seed": seed,
        "patch_size": patch_size,
        "counts": {
            "mass_train": len(mass_manifest["train"]),
            "mass_val": len(mass_manifest["val"]),
            "mass_test": len(mass_manifest["test"]),
            "loveda_road_train": len(lv_road_train),
            "landcover_road_train": len(lc_road_train),
        },
        "mass_roads": mass_manifest,
        "loveda_road_train": lv_road_train,
        "landcover_road_train": lc_road_train,
    }
    out_path = PROJECT_ROOT / "cache" / "roadplus_split.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Road+ patch manifest -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
