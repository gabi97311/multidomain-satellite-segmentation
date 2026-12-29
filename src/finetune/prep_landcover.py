"""Step 2: Split 41 LandCover.ai orthophoto maps (29/6/6, seed=42) and cache 2,000 informative 512x512 patches."""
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
from src.core.utils import PROJECT_ROOT, ensure_dir, load_config, set_seed


# LandCover.ai v1 integer ID -> Unified Dubai 5-class ID:
#   LC 0 (Background/Unpaved) -> 1 (Land)
#   LC 1 (Building)           -> 0 (Building)
#   LC 2 (Woodland)           -> 3 (Vegetation)
#   LC 3 (Water)              -> 4 (Water)
#   LC 4 (Road)               -> 2 (Road)
LC_TO_DUBAI_LUT = np.full(256, 255, dtype=np.uint8)
LC_TO_DUBAI_LUT[0] = 1
LC_TO_DUBAI_LUT[1] = 0
LC_TO_DUBAI_LUT[2] = 3
LC_TO_DUBAI_LUT[3] = 4
LC_TO_DUBAI_LUT[4] = 2


def read_tiff_rgb_and_mask(img_path: Path, msk_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read large GeoTIFF RGB image and single-channel uint8 mask."""
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        img_rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    msk = cv2.imread(str(msk_path), cv2.IMREAD_UNCHANGED)
    if msk is None:
        msk = np.array(Image.open(msk_path), dtype=np.uint8)
    if msk.ndim == 3:
        msk = msk[:, :, 0]
    remapped = LC_TO_DUBAI_LUT[msk.astype(np.uint8)]
    return img_rgb, remapped


def extract_map_candidates(
    map_name: str,
    img_path: Path,
    msk_path: Path,
    patch_size: int,
    quota: int,
    rng: random.Random,
) -> List[Tuple[str, np.ndarray, np.ndarray, Dict[str, int]]]:
    """
    Scan non-overlapping 512x512 windows on one orthophoto map and select up to `quota` patches:
    ~75% rich urban/multi-class (buildings, roads, water) + ~25% natural background/woodland.
    """
    img_rgb, mask_idx = read_tiff_rgb_and_mask(img_path, msk_path)
    h, w = mask_idx.shape

    rich: List[Tuple[float, int, int, np.ndarray]] = []
    natural: List[Tuple[int, int, np.ndarray]] = []

    for y0 in range(0, h - patch_size + 1, patch_size):
        for x0 in range(0, w - patch_size + 1, patch_size):
            m_patch = mask_idx[y0 : y0 + patch_size, x0 : x0 + patch_size]
            # Skip mostly-black padded edge tiles on orthophotos
            i_patch = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size]
            if float((i_patch.max(axis=-1) == 0).mean()) > 0.15:
                continue

            valid = m_patch[m_patch < 5]
            if valid.size < patch_size * patch_size * 0.9:
                continue
            counts = np.bincount(valid, minlength=5)
            # Priority score emphasizing minority urban classes: Building(0), Road(2), Water(4)
            n_bldg, n_land, n_road, n_veg, n_water = [int(c) for c in counts]
            has_urban = (n_bldg >= 800) or (n_road >= 800) or (n_water >= 1500)
            if has_urban:
                score = (
                    (2.5 if n_bldg >= 800 else 0.0)
                    + (2.5 if n_road >= 800 else 0.0)
                    + (1.5 if n_water >= 1500 else 0.0)
                    + (0.8 if n_veg >= 1500 else 0.0)
                    + min(n_bldg / 15000.0, 2.0)
                    + min(n_road / 15000.0, 2.0)
                    + rng.uniform(0.0, 0.35)
                )
                rich.append((score, y0, x0, counts))
            else:
                natural.append((y0, x0, counts))

    rich.sort(key=lambda t: -t[0])
    rng.shuffle(natural)

    n_rich_target = int(round(quota * 0.78))
    selected_coords: List[Tuple[int, int, np.ndarray]] = []

    for _, y0, x0, cnts in rich[:n_rich_target]:
        selected_coords.append((y0, x0, cnts))

    rem = quota - len(selected_coords)
    for y0, x0, cnts in natural[:rem]:
        selected_coords.append((y0, x0, cnts))

    # If still short, top up from remaining rich patches
    if len(selected_coords) < quota:
        for _, y0, x0, cnts in rich[n_rich_target : n_rich_target + (quota - len(selected_coords))]:
            selected_coords.append((y0, x0, cnts))

    out = []
    for y0, x0, cnts in selected_coords[:quota]:
        pid = f"lc_{map_name}_y{y0}_x{x0}"
        img_p = img_rgb[y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
        msk_p = mask_idx[y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
        cls_dict = {
            "Building": int(cnts[0]),
            "Land": int(cnts[1]),
            "Road": int(cnts[2]),
            "Vegetation": int(cnts[3]),
            "Water": int(cnts[4]),
        }
        out.append((pid, img_p, msk_p, cls_dict))
    return out


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    rng = random.Random(seed)
    patch_size = int(cfg["data"]["patch_size"])

    info_path = PROJECT_ROOT / "cache" / "landcover_info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    img_dir = Path(info["images_dir"])
    msk_dir = Path(info["masks_dir"])
    map_pairs = []
    for ip in sorted(img_dir.glob("*.tif")):
        mp = msk_dir / ip.name
        if mp.exists():
            map_pairs.append((ip.stem, ip, mp))

    if len(map_pairs) < 10:
        raise RuntimeError(f"Expected ~41 LandCover.ai maps, found {len(map_pairs)}")

    # Strict parent-map split (29 train / 6 val / 6 test, seed=42) -> zero spatial leakage
    shuffled = map_pairs[:]
    rng.shuffle(shuffled)
    splits_maps = {
        "train": sorted(shuffled[:29], key=lambda x: x[0]),
        "val": sorted(shuffled[29:35], key=lambda x: x[0]),
        "test": sorted(shuffled[35:], key=lambda x: x[0]),
    }
    target_counts = {"train": 1600, "val": 200, "test": 200}

    cache_root = PROJECT_ROOT / "cache" / "landcover_patches_512"
    manifest: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_class_pixels: Dict[str, Dict[str, int]] = {
        s: {c: 0 for c in ["Building", "Land", "Road", "Vegetation", "Water"]}
        for s in ("train", "val", "test")
    }

    for s_name in ("train", "val", "test"):
        sub_dir = ensure_dir(cache_root / s_name)
        for old in sub_dir.glob("*.npy"):
            old.unlink()

        maps = splits_maps[s_name]
        target = target_counts[s_name]
        per_map_quota = int(np.ceil(target / len(maps))) + 4
        print(f"\nExtracting {target} patches for LandCover.ai {s_name.upper()} across {len(maps)} maps...", flush=True)

        collected = []
        for idx, (m_name, ip, mp) in enumerate(maps, start=1):
            patches = extract_map_candidates(m_name, ip, mp, patch_size=patch_size, quota=per_map_quota, rng=rng)
            collected.extend(patches)
            if idx % 5 == 0 or idx == len(maps):
                print(f"  [{s_name.upper()}] processed {idx}/{len(maps)} maps ({len(collected)} candidate patches)", flush=True)

        rng.shuffle(collected)
        chosen = collected[:target]
        for pid, img_p, msk_p, cls_dict in chosen:
            img_out = sub_dir / f"{pid}_img.npy"
            msk_out = sub_dir / f"{pid}_msk.npy"
            np.save(img_out, img_p)
            np.save(msk_out, msk_p)
            for cname, cnt in cls_dict.items():
                split_class_pixels[s_name][cname] += cnt
            manifest[s_name].append(
                {
                    "patch_id": pid,
                    "domain": "landcover",
                    "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                    "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                }
            )

    summary = {
        "seed": seed,
        "patch_size": patch_size,
        "parent_maps": {s: [m[0] for m in splits_maps[s]] for s in ("train", "val", "test")},
        "patch_counts": {s: len(manifest[s]) for s in ("train", "val", "test")},
        "class_pixels_per_split": split_class_pixels,
        "cached_patches": manifest,
    }
    out_split = PROJECT_ROOT / "cache" / "landcover_split.json"
    out_split.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LANDCOVER.AI 2,000-PATCH CACHE SUMMARY ===", flush=True)
    for s in ("train", "val", "test"):
        cp = split_class_pixels[s]
        tot = max(sum(cp.values()), 1)
        dist = ", ".join(f"{k}: {100*v/tot:.1f}%" for k, v in cp.items())
        print(f"  {s.upper():5s}: {len(manifest[s]):4d} patches ({len(splits_maps[s]):2d} maps) | [{dist}]", flush=True)
    print(f"Saved {out_split}", flush=True)


if __name__ == "__main__":
    main()
