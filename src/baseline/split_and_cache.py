"""Step 2: Parent-tile 70/15/15 split (seed=42 -> split.json), 512x512 patch cache, and train-only stats."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.utils import (
    PROJECT_ROOT,
    encode_rgb_mask,
    ensure_dir,
    get_class_definitions,
    load_config,
    set_seed,
)


def edge_aligned_starts(length: int, patch_size: int) -> List[int]:
    """Return sorted start positions covering [0, length) with patch_size windows (assumes length >= patch_size)."""
    starts = list(range(0, length - patch_size + 1, patch_size))
    if starts[-1] != length - patch_size:
        starts.append(length - patch_size)
    return sorted(set(starts))


def estimate_tile_patches(records: List[Dict[str, Any]], patch_size: int) -> Dict[str, int]:
    """Count non-overlapping ceil(H/P)*ceil(W/P) patches per parent tile."""
    counts: Dict[str, int] = {}
    for r in records:
        t = r["parent_tile"]
        nh = math.ceil(r["height"] / patch_size)
        nw = math.ceil(r["width"] / patch_size)
        counts[t] = counts.get(t, 0) + nh * nw
    return counts


def select_parent_tile_split(
    data_info: Dict[str, Any],
    class_names: List[str],
    patch_size: int,
    target_ratios: Dict[str, float],
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Split strictly by PARENT TILE (~70/15/15) with seed=42.
    Ensures every one of the 5 target classes appears in train, val, and test,
    and picks the stratified partition closest to target patch ratios and global class balance.
    """
    parent_tiles = sorted(data_info["parent_tiles"])
    n_tiles = len(parent_tiles)
    n_val = max(1, round(n_tiles * target_ratios["val"]))
    n_test = max(1, round(n_tiles * target_ratios["test"]))
    n_train = n_tiles - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Not enough parent tiles ({n_tiles}) to form train/val/test.")

    tile_summary = data_info["per_tile_summary"]
    tile_patches = estimate_tile_patches(data_info["records"], patch_size)
    total_patches = sum(tile_patches.values())

    # Global 5-class proportions
    global_cls = np.array(
        [sum(tile_summary[t]["class_pixels"][c] for t in parent_tiles) for c in class_names],
        dtype=np.float64,
    )
    global_dist = global_cls / global_cls.sum()

    # Deterministic seeded ordering of all parent tiles before enumerating combinations
    rng = random.Random(seed)
    shuffled_tiles = parent_tiles[:]
    rng.shuffle(shuffled_tiles)

    from itertools import combinations

    best_score = float("inf")
    best_split = None
    valid_count = 0

    for val_tuple in combinations(shuffled_tiles, n_val):
        val_set = set(val_tuple)
        rem_after_val = [t for t in shuffled_tiles if t not in val_set]
        for test_tuple in combinations(rem_after_val, n_test):
            test_set = set(test_tuple)
            train_list = sorted([t for t in shuffled_tiles if t not in val_set and t not in test_set])
            val_list = sorted(val_tuple)
            test_list = sorted(test_tuple)

            splits = {"train": train_list, "val": val_list, "test": test_list}

            # Verify all 5 classes appear in each subset
            cls_counts = {}
            possible = True
            for s_name, t_list in splits.items():
                arr = np.array(
                    [sum(tile_summary[t]["class_pixels"][c] for t in t_list) for c in class_names],
                    dtype=np.float64,
                )
                if np.any(arr <= 0):
                    possible = False
                    break
                cls_counts[s_name] = arr

            if not possible:
                continue

            valid_count += 1
            # Patch share L1 distance to target (0.70, 0.15, 0.15)
            p_shares = {
                s_name: sum(tile_patches[t] for t in t_list) / total_patches
                for s_name, t_list in splits.items()
            }
            ratio_err = sum(abs(p_shares[s] - target_ratios[s]) for s in ("train", "val", "test"))

            # Class proportion L1 divergence across train, val, test vs global distribution
            cls_err = 0.0
            for s_name in ("train", "val", "test"):
                dist = cls_counts[s_name] / cls_counts[s_name].sum()
                cls_err += float(np.abs(dist - global_dist).mean())

            score = ratio_err + 0.8 * cls_err
            if score < best_score:
                best_score = score
                best_split = (splits, cls_counts, p_shares)

    if best_split is None:
        raise RuntimeError(
            "IMPOSSIBLE SPLIT: No parent-tile partition has all 5 classes present in train, val, and test!"
        )

    splits, cls_counts, p_shares = best_split
    return {
        "seed": seed,
        "num_valid_partitions_checked": valid_count,
        "all_classes_present_in_every_subset": True,
        "parent_tiles": splits,
        "estimated_patch_shares": {k: round(v, 4) for k, v in p_shares.items()},
        "class_pixels_per_split": {
            s: {class_names[i]: int(cls_counts[s][i]) for i in range(len(class_names))}
            for s in ("train", "val", "test")
        },
    }


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    data_info_path = PROJECT_ROOT / cfg["data"]["data_info_file"]
    with open(data_info_path, "r", encoding="utf-8") as f:
        data_info = json.load(f)

    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    patch_size = int(cfg["data"]["patch_size"])
    ignore_index = int(cfg["data"]["ignore_index"])
    num_classes = int(cfg["data"]["num_classes"])

    split_meta = select_parent_tile_split(
        data_info=data_info,
        class_names=class_names,
        patch_size=patch_size,
        target_ratios=cfg["data"]["split_ratios"],
        seed=seed,
    )

    tile_to_split: Dict[str, str] = {}
    for s_name, t_list in split_meta["parent_tiles"].items():
        for t in t_list:
            tile_to_split[t] = s_name

    # Prepare cache folders
    cache_root = PROJECT_ROOT / cfg["data"]["patch_cache_dir"]
    for sub in ("train", "val"):
        d = ensure_dir(cache_root / sub)
        for old in d.glob("*.npy"):
            old.unlink()

    records_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    patch_manifest: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}

    # Online accumulators for train-only RGB mean/std (in [0, 1] float64) and train class pixel counts
    train_rgb_sum = np.zeros(3, dtype=np.float64)
    train_rgb_sq_sum = np.zeros(3, dtype=np.float64)
    train_total_img_pixels = 0
    train_class_counts = np.zeros(num_classes, dtype=np.int64)

    for rec in data_info["records"]:
        s_name = tile_to_split[rec["parent_tile"]]
        records_by_split[s_name].append(rec)

        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

        # Deterministic exact encoding: 0..4 for target classes, 255 for Unlabeled (#9B9B9B) and Unknown (#000000)
        mask_idx = encode_rgb_mask(mask_rgb, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)
        h, w = mask_idx.shape

        if s_name == "train":
            # Accumulate train-only pixel stats on original unpadded train images (leak-free & unbiassed by padding)
            img_f = img_rgb.astype(np.float64) / 255.0
            train_rgb_sum += img_f.sum(axis=(0, 1))
            train_rgb_sq_sum += np.square(img_f).sum(axis=(0, 1))
            train_total_img_pixels += h * w
            valid_m = mask_idx[mask_idx != ignore_index]
            if valid_m.size > 0:
                train_class_counts += np.bincount(valid_m, minlength=num_classes)

            # Reflect-pad small images (< 512) up to 512
            pad_h = max(0, patch_size - h)
            pad_w = max(0, patch_size - w)
            if pad_h > 0 or pad_w > 0:
                img_work = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                mask_work = cv2.copyMakeBorder(mask_idx, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            else:
                img_work, mask_work = img_rgb, mask_idx

            hp, wp = mask_work.shape
            ys = edge_aligned_starts(hp, patch_size)
            xs = edge_aligned_starts(wp, patch_size)
            for y0 in ys:
                for x0 in xs:
                    p_idx = len(patch_manifest["train"])
                    p_id = f"train_{p_idx:04d}_{rec['sample_id']}_y{y0}_x{x0}"
                    img_p = img_work[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    msk_p = mask_work[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    img_out = cache_root / "train" / f"{p_id}_img.npy"
                    msk_out = cache_root / "train" / f"{p_id}_msk.npy"
                    np.save(img_out, img_p)
                    np.save(msk_out, msk_p)
                    patch_manifest["train"].append(
                        {
                            "patch_id": p_id,
                            "sample_id": rec["sample_id"],
                            "parent_tile": rec["parent_tile"],
                            "y0": y0,
                            "x0": x0,
                            "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                            "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                        }
                    )

        elif s_name == "val":
            # Reflect-pad image to multiple of 512; constant-pad mask with ignore_index=255 so every pixel is scored once
            ceil_h = math.ceil(h / patch_size) * patch_size
            ceil_w = math.ceil(w / patch_size) * patch_size
            pad_h = ceil_h - h
            pad_w = ceil_w - w
            if pad_h > 0 or pad_w > 0:
                img_work = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                mask_work = cv2.copyMakeBorder(
                    mask_idx, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=ignore_index
                )
            else:
                img_work, mask_work = img_rgb, mask_idx

            for y0 in range(0, ceil_h, patch_size):
                for x0 in range(0, ceil_w, patch_size):
                    p_idx = len(patch_manifest["val"])
                    p_id = f"val_{p_idx:04d}_{rec['sample_id']}_y{y0}_x{x0}"
                    img_p = img_work[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    msk_p = mask_work[y0 : y0 + patch_size, x0 : x0 + patch_size]
                    img_out = cache_root / "val" / f"{p_id}_img.npy"
                    msk_out = cache_root / "val" / f"{p_id}_msk.npy"
                    np.save(img_out, img_p)
                    np.save(msk_out, msk_p)
                    patch_manifest["val"].append(
                        {
                            "patch_id": p_id,
                            "sample_id": rec["sample_id"],
                            "parent_tile": rec["parent_tile"],
                            "y0": y0,
                            "x0": x0,
                            "orig_h": h,
                            "orig_w": w,
                            "img_npy": str(img_out.relative_to(PROJECT_ROOT)),
                            "msk_npy": str(msk_out.relative_to(PROJECT_ROOT)),
                        }
                    )

    # Finalize train-only RGB mean/std and balanced inverse-frequency class weights
    rgb_mean = (train_rgb_sum / train_total_img_pixels).tolist()
    rgb_var = (train_rgb_sq_sum / train_total_img_pixels) - np.square(rgb_mean)
    rgb_std = np.sqrt(np.maximum(rgb_var, 1e-12)).tolist()

    total_valid_train_px = int(train_class_counts.sum())
    raw_inv_weights = total_valid_train_px / (num_classes * np.maximum(train_class_counts.astype(np.float64), 1.0))
    # Normalize weights so mean == 1.0
    class_weights = (raw_inv_weights / raw_inv_weights.mean()).tolist()

    # Save split.json
    split_output = {
        "seed": seed,
        "patch_size": patch_size,
        "all_classes_present_in_every_subset": split_meta["all_classes_present_in_every_subset"],
        "parent_tiles": split_meta["parent_tiles"],
        "image_counts": {s: len(records_by_split[s]) for s in ("train", "val", "test")},
        "patch_counts": {
            "train": len(patch_manifest["train"]),
            "val": len(patch_manifest["val"]),
            "test_full_images": len(records_by_split["test"]),
        },
        "estimated_patch_shares": split_meta["estimated_patch_shares"],
        "class_pixels_per_split": split_meta["class_pixels_per_split"],
        "samples": {
            s: [
                {
                    "sample_id": r["sample_id"],
                    "parent_tile": r["parent_tile"],
                    "image_path": r["image_path"],
                    "mask_path": r["mask_path"],
                    "height": r["height"],
                    "width": r["width"],
                }
                for r in records_by_split[s]
            ]
            for s in ("train", "val", "test")
        },
        "cached_patches": patch_manifest,
    }
    split_path = PROJECT_ROOT / cfg["data"]["split_file"]
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_output, f, indent=2)

    # Save train_stats.json
    stats_output = {
        "fitted_on": "train_only",
        "train_parent_tiles": split_meta["parent_tiles"]["train"],
        "train_rgb_mean": [round(x, 6) for x in rgb_mean],
        "train_rgb_std": [round(x, 6) for x in rgb_std],
        "imagenet_rgb_mean": [0.485, 0.456, 0.406],
        "imagenet_rgb_std": [0.229, 0.224, 0.225],
        "train_class_pixel_counts": {class_names[i]: int(train_class_counts[i]) for i in range(num_classes)},
        "class_weights_list": [round(x, 6) for x in class_weights],
        "class_weights_by_name": {class_names[i]: round(class_weights[i], 6) for i in range(num_classes)},
    }
    stats_path = PROJECT_ROOT / cfg["data"]["stats_file"]
    ensure_dir(stats_path.parent)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_output, f, indent=2)

    print("=== PARENT-TILE SPLIT SUMMARY (seed=42) ===")
    for s in ("train", "val", "test"):
        tiles = split_meta["parent_tiles"][s]
        n_img = len(records_by_split[s])
        p_share = 100.0 * split_meta["estimated_patch_shares"][s]
        print(f"  {s.upper():5s}: tiles={tiles} | images={n_img}/72 ({100*n_img/72:.1f}%) | patch_share={p_share:.1f}%")
        cp = split_meta["class_pixels_per_split"][s]
        tot_s = sum(cp.values())
        dist_str = ", ".join(f"{c}: {100*cp[c]/tot_s:.1f}%" for c in class_names)
        print(f"         classes=[{dist_str}]")

    print(f"\nCached 512x512 patches: train={len(patch_manifest['train'])}, val={len(patch_manifest['val'])}")
    print(f"Train-only RGB mean: {stats_output['train_rgb_mean']}")
    print(f"Train-only RGB std : {stats_output['train_rgb_std']}")
    print(f"Train-only class weights: {stats_output['class_weights_by_name']}")
    print(f"Saved {split_path} and {stats_path}")


if __name__ == "__main__":
    main()
