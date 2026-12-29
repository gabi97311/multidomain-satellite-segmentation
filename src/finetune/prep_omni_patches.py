"""
Prepare high-resolution (0.3m - 0.5m/px) water-diverse 512x512 patches for U-Net (ResNet-34) Omni:
  1. DeepGlobe Land Cover Water (0.5 m/px Maxar RGB, strict parent-scene 80/10/10 split into train/val/test):
     - Encodes masks into exact partial-label Water codes:
         21  = True Water (mask == 4: turquoise seas/lakes with waves, muddy brown rivers, fish ponds, canals)
         20  = Confirmed Non-Water (mask in {0,1,2,3,5}: buildings, beaches, roads, crop fields, forests)
         255 = Unknown / Ignore (mask == 6)
     - Extracts BOTH native 512x512 crops (including open-water wave patches & shorelines) AND 1224->512 wide river crops!
  2. Unseen LoveDA 0.3m Water-Rich 5-Class Train tiles (Rural + Urban muddy rivers, aquaculture ponds, lakes):
     - Full 5-class human labels via LOVEDA_TO_DUBAI_LUT (native 512x512 + wide 1024->512).
  3. Water-Mined LandCover.ai 5-Class Train patches (strictly from the 29 Train parent maps -> zero Val/Test leakage).
Saves manifest to cache/omni_water_split.json.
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


def encode_dg_water_partial(m_id: np.ndarray) -> np.ndarray:
    """Map DeepGlobe class IDs (0..6) -> 21 (Water), 20 (Non-Water), 255 (Unknown)."""
    out = np.full(m_id.shape, 255, dtype=np.uint8)
    valid_non_water = (m_id <= 5) & (m_id != 4)
    out[valid_non_water] = 20
    out[m_id == 4] = 21
    return out


def prep_deepglobe_water_patches(
    patch_size: int,
    rng: random.Random,
    cache_root: Path,
) -> Dict[str, List[Dict[str, Any]]]:
    dg_root = PROJECT_ROOT / "data" / "deepglobe_water"
    img_dir = dg_root / "images"
    msk_dir = dg_root / "masks"

    pairs = []
    for ip in sorted(img_dir.glob("*.jpg")):
        mp = msk_dir / f"{ip.stem}.png"
        if mp.exists():
            pairs.append((ip.stem, ip, mp))

    if len(pairs) < 15:
        raise RuntimeError(f"Expected >= 15 DeepGlobe water scenes, found {len(pairs)}")

    # Strict parent-scene 80/10/10 split (zero spatial leakage between train/val/test)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_val = max(6, int(round(n * 0.10)))
    n_test = max(8, int(round(n * 0.10)))
    splits_scenes = {
        "train": shuffled[: n - n_val - n_test],
        "val": shuffled[n - n_val - n_test : n - n_test],
        "test": shuffled[n - n_test :],
    }

    targets = {"train": 560, "val": 80, "test": 100}
    out_manifest: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for s_name in ("train", "val", "test"):
        sub_dir = ensure_dir(cache_root / f"dg_water_{s_name}")
        for old in sub_dir.glob("*.npy"):
            old.unlink()

        candidates: List[Tuple[float, str, np.ndarray, np.ndarray]] = []
        for stem, ip, mp in splits_scenes[s_name]:
            img_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            m_id = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or m_id is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            m_enc = encode_dg_water_partial(m_id)
            h, w = m_enc.shape

            step = 512
            for y0 in range(0, h - patch_size + 1, step):
                for x0 in range(0, w - patch_size + 1, step):
                    i_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    m_p = m_enc[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    valid_px = int((m_p != 255).sum())
                    if valid_px < patch_size * patch_size * 0.80:
                        continue
                    water_px = int((m_p == 21).sum())
                    if water_px < 1500:
                        continue
                    w_frac = water_px / float(max(valid_px, 1))
                    # Reward BOTH shoreline/river transitions (0.10 <= w_frac <= 0.85) AND open-water wave patches (w_frac > 0.85)!
                    is_shore = 1.0 if 0.08 <= w_frac <= 0.85 else 0.55
                    sc = is_shore + min(w_frac * 2.2, 1.8) + rng.uniform(0.0, 0.4)
                    candidates.append((sc, f"{stem}_y{y0}_x{x0}", i_p.copy(), m_p.copy()))

            # Wide-context 1224x1224 -> 512x512 crops for wide muddy rivers & large lakes/coasts!
            if s_name == "train" and h >= 1224 and w >= 1224:
                ws = 1224
                for y0 in (0, h - ws):
                    for x0 in (0, w - ws):
                        ic = cv2.resize(img_rgb[y0 : y0 + ws, x0 : x0 + ws], (patch_size, patch_size), interpolation=cv2.INTER_AREA)
                        mc = cv2.resize(m_enc[y0 : y0 + ws, x0 : x0 + ws], (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                        w_px = int((mc == 21).sum())
                        if w_px >= 6000 and float((mc != 255).mean()) >= 0.85:
                            sc = 1.6 + min(w_px / 60000.0, 1.6) + rng.uniform(0.0, 0.35)
                            candidates.append((sc, f"{stem}_wide_y{y0}_x{x0}", ic, mc))

        if s_name == "train":
            candidates.sort(key=lambda t: -t[0])
            pool = candidates[: min(len(candidates), int(targets[s_name] * 1.4))]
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
                    "domain": "deepglobe_water",
                    "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                    "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                }
            )
        print(
            f"  [DeepGlobe 0.5m Water {s_name.upper()}] cached {len(out_manifest[s_name])} patches "
            f"from {len(splits_scenes[s_name])} parent 2448x2448 scenes ({len(candidates)} candidates)",
            flush=True,
        )
    return out_manifest


def prep_loveda_water_5class_patches(
    patch_size: int,
    rng: random.Random,
    cache_root: Path,
    target: int = 680,
) -> List[Dict[str, Any]]:
    sub_dir = ensure_dir(cache_root / "loveda_water_train")
    for old in sub_dir.glob("*.npy"):
        old.unlink()

    img_dir = PROJECT_ROOT / "data" / "loveda_water_extra" / "images"
    msk_dir = PROJECT_ROOT / "data" / "loveda_water_extra" / "masks"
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
                w_px = int(cnts[4])
                if w_px < 8000:
                    continue
                sc = min(w_px / 35000.0, 2.8) + (0.5 if cnts[0] > 1500 else 0.0) + (0.5 if cnts[2] > 1500 else 0.0) + rng.uniform(0.0, 0.35)
                candidates.append((sc, f"{ip.stem}_y{y0}_x{x0}", i_p.copy(), m_p.copy()))

        if h >= 1024 and w >= 1024:
            iw = cv2.resize(img_rgb, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
            mw = cv2.resize(msk_idx, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
            valid = mw[mw < 5]
            if valid.size >= patch_size * patch_size * 0.72:
                cnts = np.bincount(valid, minlength=5)
                w_px = int(cnts[4])
                if w_px >= 9000:
                    sc = min(w_px / 35000.0, 2.8) + 0.55 + rng.uniform(0.0, 0.3)
                    candidates.append((sc, f"{ip.stem}_wide512", iw, mw))

    candidates.sort(key=lambda t: -t[0])
    pool = candidates[: min(len(candidates), int(target * 1.35))]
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
                "domain": "loveda_water_extra",
                "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
            }
        )
    print(f"  [LoveDA 0.3m Water 5-Class TRAIN] cached {len(out)} patches (from {len(candidates)} candidates)", flush=True)
    return out


def mine_landcover_train_water(
    patch_size: int,
    rng: random.Random,
    cache_root: Path,
    target: int = 240,
) -> List[Dict[str, Any]]:
    """Mine river/lake 5-class patches STRICTLY from the 29 Train maps of LandCover.ai."""
    sub_dir = ensure_dir(cache_root / "landcover_water_train")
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

    for m_name in train_maps:
        ip = img_dir / f"{m_name}.tif"
        mp = msk_dir / f"{m_name}.tif"
        if not ip.exists() or not mp.exists():
            continue
        img_rgb, mask_idx = read_tiff_rgb_and_mask(ip, mp)
        h, w = mask_idx.shape
        per_map = []
        for y0 in range(0, h - patch_size + 1, 512):
            for x0 in range(0, w - patch_size + 1, 512):
                m_p = mask_idx[y0 : y0 + patch_size, x0 : x0 + patch_size]
                w_px = int((m_p == 4).sum())
                if w_px < 12000:
                    continue
                i_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
                if float((i_p.max(axis=-1) == 0).mean()) > 0.10:
                    continue
                if int((m_p < 5).sum()) < patch_size * patch_size * 0.92:
                    continue
                sc = min(w_px / 40000.0, 2.5) + rng.uniform(0.0, 0.3)
                per_map.append((sc, f"lcw_{m_name}_y{y0}_x{x0}", i_p.copy(), m_p.copy()))
        per_map.sort(key=lambda t: -t[0])
        candidates.extend(per_map[:16])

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
                "domain": "landcover_water_extra",
                "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
            }
        )
    print(f"  [LandCover Water Extra TRAIN] cached {len(out)} 5-class river/lake patches", flush=True)
    return out


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed + 31)
    patch_size = int(cfg["data"]["patch_size"])

    cache_root = ensure_dir(PROJECT_ROOT / "cache" / "omni_water_patches_512")
    print("=== Preparing High-Res Multi-Source Water Patches (0.3m - 0.5m/px) ===", flush=True)
    dg_manifest = prep_deepglobe_water_patches(patch_size=patch_size, rng=rng, cache_root=cache_root)
    lv_water_train = prep_loveda_water_5class_patches(patch_size=patch_size, rng=rng, cache_root=cache_root, target=680)
    lc_water_train = mine_landcover_train_water(patch_size=patch_size, rng=rng, cache_root=cache_root, target=240)

    summary = {
        "seed": seed,
        "patch_size": patch_size,
        "counts": {
            "dg_water_train": len(dg_manifest["train"]),
            "dg_water_val": len(dg_manifest["val"]),
            "dg_water_test": len(dg_manifest["test"]),
            "loveda_water_train": len(lv_water_train),
            "landcover_water_train": len(lc_water_train),
        },
        "deepglobe_water": dg_manifest,
        "loveda_water_train": lv_water_train,
        "landcover_water_train": lc_water_train,
    }
    out_path = PROJECT_ROOT / "cache" / "omni_water_split.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Omni water patch manifest -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
