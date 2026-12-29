"""Step 2: Split LoveDA Urban 1024x1024 images (parent-image level, seed=42) and cache multi-scale 512x512 patches."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.utils import PROJECT_ROOT, ensure_dir, load_config, set_seed


# Official LoveDA 7-class mask ID -> Unified 5-class Dubai ID (0..4, ignore=255):
#   0: No-Data      -> 255 (ignore_index)
#   1: Background   -> 1 (Land)
#   2: Building     -> 0 (Building)
#   3: Road         -> 2 (Road)
#   4: Water        -> 4 (Water)
#   5: Barren       -> 1 (Land)
#   6: Forest       -> 3 (Vegetation)
#   7: Agriculture  -> 3 (Vegetation)
LOVEDA_TO_DUBAI_LUT = np.full(256, 255, dtype=np.uint8)
LOVEDA_TO_DUBAI_LUT[0] = 255
LOVEDA_TO_DUBAI_LUT[1] = 1
LOVEDA_TO_DUBAI_LUT[2] = 0
LOVEDA_TO_DUBAI_LUT[3] = 2
LOVEDA_TO_DUBAI_LUT[4] = 4
LOVEDA_TO_DUBAI_LUT[5] = 1
LOVEDA_TO_DUBAI_LUT[6] = 3
LOVEDA_TO_DUBAI_LUT[7] = 3


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed)
    patch_size = int(cfg["data"]["patch_size"])

    info_path = PROJECT_ROOT / "cache" / "loveda_info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    img_dir = Path(info["urban_images_dir"])
    msk_dir = Path(info["urban_masks_dir"])
    pairs = []
    for ip in sorted(img_dir.glob("*.png")):
        mp = msk_dir / ip.name
        if mp.exists():
            pairs.append((ip.stem, ip, mp))

    if len(pairs) < 50:
        raise RuntimeError(f"Expected hundreds of LoveDA Urban images, found {len(pairs)}")

    # Split strictly by parent 1024x1024 tile (80% train / 10% val / 10% test, seed=42)
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_val = max(40, int(round(n * 0.10)))
    n_test = max(40, int(round(n * 0.10)))
    splits_imgs = {
        "train": shuffled[: n - n_val - n_test],
        "val": shuffled[n - n_val - n_test : n - n_test],
        "test": shuffled[n - n_test :],
    }

    target_counts = {"train": 1150, "val": 150, "test": 150}
    cache_root = PROJECT_ROOT / "cache" / "loveda_patches_512"
    manifest: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    class_names = ["Building", "Land", "Road", "Vegetation", "Water"]
    split_class_pixels = {s: {c: 0 for c in class_names} for s in ("train", "val", "test")}

    for s_name in ("train", "val", "test"):
        sub_dir = ensure_dir(cache_root / s_name)
        for old in sub_dir.glob("*.npy"):
            old.unlink()

        img_list = splits_imgs[s_name]
        candidates = []

        for stem, ip, mp in img_list:
            img_bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            msk_raw = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            if img_bgr is None or msk_raw is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if msk_raw.ndim == 3:
                msk_raw = msk_raw[:, :, 0]
            msk_idx = LOVEDA_TO_DUBAI_LUT[msk_raw.astype(np.uint8)]
            h, w = msk_idx.shape

            # Extract native 512x512 quadrants (4 per 1024x1024 tile)
            for y0 in range(0, h - patch_size + 1, patch_size):
                for x0 in range(0, w - patch_size + 1, patch_size):
                    i_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    m_p = msk_idx[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    valid = m_p[m_p < 5]
                    if valid.size < patch_size * patch_size * 0.70:
                        continue
                    cnts = np.bincount(valid, minlength=5)
                    # Score prioritizing rich urban buildings + roads + diverse scenes
                    score = (
                        min(int(cnts[0]) / 25000.0, 2.5)
                        + min(int(cnts[2]) / 15000.0, 1.5)
                        + (0.5 if cnts[3] > 2000 else 0.0)
                        + (0.5 if cnts[4] > 2000 else 0.0)
                        + rng.uniform(0.0, 0.4)
                    )
                    candidates.append((score, f"lv_{stem}_y{y0}_x{x0}", i_p.copy(), m_p.copy(), cnts))

            # For Train only: also add 2x wide-angle downscaled (1024->512) urban context patch (helps Google Maps zoom!)
            if s_name == "train" and h >= 1024 and w >= 1024 and rng.random() < 0.65:
                i_wide = cv2.resize(img_rgb, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
                m_wide = cv2.resize(msk_idx, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                valid = m_wide[m_wide < 5]
                if valid.size >= patch_size * patch_size * 0.70:
                    cnts = np.bincount(valid, minlength=5)
                    score = (
                        min(int(cnts[0]) / 25000.0, 2.5)
                        + min(int(cnts[2]) / 15000.0, 1.5)
                        + 0.35
                        + rng.uniform(0.0, 0.3)
                    )
                    candidates.append((score, f"lv_{stem}_wide512", i_wide, m_wide, cnts))

        if s_name == "train":
            candidates.sort(key=lambda t: -t[0])
            top_pool = candidates[: min(len(candidates), int(target_counts[s_name] * 1.25))]
            rng.shuffle(top_pool)
            chosen = top_pool[: target_counts[s_name]]
        else:
            rng.shuffle(candidates)
            chosen = candidates[: target_counts[s_name]]

        for _, pid, i_p, m_p, cnts in chosen:
            img_out = sub_dir / f"{pid}_img.npy"
            msk_out = sub_dir / f"{pid}_msk.npy"
            np.save(img_out, i_p)
            np.save(msk_out, m_p)
            for ci, cname in enumerate(class_names):
                split_class_pixels[s_name][cname] += int(cnts[ci])
            manifest[s_name].append(
                {
                    "patch_id": pid,
                    "domain": "loveda_urban",
                    "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                    "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                }
            )

    out_split = PROJECT_ROOT / "cache" / "loveda_split.json"
    summary = {
        "seed": seed,
        "patch_size": patch_size,
        "parent_image_counts": {s: len(splits_imgs[s]) for s in ("train", "val", "test")},
        "patch_counts": {s: len(manifest[s]) for s in ("train", "val", "test")},
        "class_pixels_per_split": split_class_pixels,
        "cached_patches": manifest,
    }
    out_split.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LOVEDA URBAN 512x512 PATCH CACHE SUMMARY ===", flush=True)
    for s in ("train", "val", "test"):
        cp = split_class_pixels[s]
        tot = max(sum(cp.values()), 1)
        dist = ", ".join(f"{k}: {100*v/tot:.1f}%" for k, v in cp.items())
        print(f"  {s.upper():5s}: {len(manifest[s]):4d} patches ({len(splits_imgs[s]):3d} parent tiles) | [{dist}]", flush=True)
    print(f"Saved {out_split}", flush=True)


if __name__ == "__main__":
    main()
