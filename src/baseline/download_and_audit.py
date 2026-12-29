"""Step 1: Download Dubai MBRSC dataset via kagglehub, inspect parent tiles/images, and verify mask colors."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import kagglehub
import numpy as np

# Allow running directly as `python src/download_and_audit.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.utils import PROJECT_ROOT, ensure_dir, get_class_definitions, load_config


def download_dataset(handle: str) -> Path:
    """Download dataset via kagglehub. Never embeds credentials; prints clear instructions on auth error."""
    os.environ.setdefault("KAGGLEHUB_CACHE", str(PROJECT_ROOT / "data" / "kagglehub_cache"))
    try:
        print(f"Downloading / locating Kaggle dataset: {handle} ...")
        data_path = kagglehub.dataset_download(handle)
        print(f"Dataset path returned by kagglehub: {data_path}")
        return Path(data_path)
    except Exception as exc:
        msg = str(exc)
        print("\n[ERROR] Failed to download dataset with kagglehub:", msg)
        print(
            "\n=== HOW TO SET YOUR KAGGLE TOKEN (DO NOT PUT IT IN CODE) ===\n"
            "Option A (Environment variable in PowerShell):\n"
            '  $env:KAGGLE_API_TOKEN = "<your_kaggle_token>"\n'
            "  (or legacy pair: $env:KAGGLE_USERNAME / $env:KAGGLE_KEY)\n"
            "Option B (Standard kaggle.json file):\n"
            "  1. Go to https://www.kaggle.com/settings -> API -> Create New Token\n"
            "  2. Save the downloaded kaggle.json to: %USERPROFILE%\\.kaggle\\kaggle.json\n"
        )
        sys.exit(2)


def discover_tiles_and_pairs(data_root: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    """Inspect folder hierarchy, locate parent tile folders, and pair images with masks."""
    # Find where 'Tile *' folders live (sometimes nested under 'Semantic segmentation dataset')
    tile_dirs: List[Path] = []
    search_root = data_root
    for candidate in [data_root] + [p for p in data_root.rglob("*") if p.is_dir()]:
        children = sorted([d for d in candidate.iterdir() if d.is_dir() and d.name.lower().startswith("tile")])
        if children:
            search_root = candidate
            tile_dirs = children
            break

    if not tile_dirs:
        raise FileNotFoundError(f"Could not find 'Tile *' directories inside {data_root}")

    records: List[Dict[str, Any]] = []
    for tile_dir in sorted(tile_dirs, key=lambda p: p.name):
        img_dir = tile_dir / "images"
        mask_dir = tile_dir / "masks"
        if not img_dir.exists() or not mask_dir.exists():
            print(f"[WARN] Skipping {tile_dir}: missing images/ or masks/ subfolder")
            continue

        img_files = sorted([f for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}])
        mask_files = sorted([f for f in mask_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"}])

        mask_by_stem = {m.stem: m for m in mask_files}
        for img_path in img_files:
            mask_path = mask_by_stem.get(img_path.stem)
            if mask_path is None:
                raise FileNotFoundError(f"Missing matching mask for {img_path}")
            records.append(
                {
                    "parent_tile": tile_dir.name,
                    "stem": img_path.stem,
                    "sample_id": f"{tile_dir.name.replace(' ', '_')}_{img_path.stem}",
                    "image_path": str(img_path),
                    "mask_path": str(mask_path),
                    "image_ext": img_path.suffix.lower(),
                    "mask_ext": mask_path.suffix.lower(),
                }
            )
    return search_root, records


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def main() -> None:
    cfg = load_config()
    data_root = download_dataset(cfg["data"]["kaggle_handle"])

    print("\n=== RAW DIRECTORY CONTENTS ===")
    for p in sorted(data_root.rglob("*")):
        rel = p.relative_to(data_root)
        if len(rel.parts) <= 2:
            kind = "[DIR] " if p.is_dir() else "[FILE]"
            print(f"  {kind} {rel}")

    dataset_root, records = discover_tiles_and_pairs(data_root)
    classes_json_path = dataset_root / "classes.json"
    dataset_classes_json = None
    if classes_json_path.exists():
        with open(classes_json_path, "r", encoding="utf-8") as f:
            dataset_classes_json = json.load(f)
        print("\nFound classes.json in dataset:")
        for c in dataset_classes_json.get("classes", []):
            print(f"  - {c.get('title')}: {c.get('color')}")

    parent_tiles = sorted({r["parent_tile"] for r in records})
    print("\n=== PARENT TILES & IMAGES SUMMARY ===")
    print(f"Dataset root       : {dataset_root}")
    print(f"Parent tiles count : {len(parent_tiles)} ({', '.join(parent_tiles)})")
    print(f"Total image-mask pairs: {len(records)}")

    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    known_hex_to_name: Dict[str, str] = {}
    for (r, g, b), idx in rgb_to_idx.items():
        hx = rgb_to_hex((r, g, b))
        known_hex_to_name[hx] = "Unlabeled" if idx == cfg["data"]["ignore_index"] else class_names[idx]

    known_palette_rgbs = np.array(list(rgb_to_idx.keys()), dtype=np.float32)
    known_palette_names = [known_hex_to_name[rgb_to_hex(rgb)] for rgb in rgb_to_idx.keys()]

    global_color_counts: Counter = Counter()
    unknown_color_files: Dict[str, set] = defaultdict(set)
    per_tile_summary: Dict[str, Dict[str, Any]] = {}

    for tile in parent_tiles:
        per_tile_summary[tile] = {
            "num_images": 0,
            "resolutions": set(),
            "class_pixels": {name: 0 for name in class_names + ["Unlabeled", "Unknown"]},
        }

    for rec in records:
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        if img_bgr is None or mask_bgr is None:
            raise RuntimeError(f"Failed to read image or mask for {rec['sample_id']}")

        if img_bgr.shape[:2] != mask_bgr.shape[:2]:
            raise ValueError(
                f"Shape mismatch for {rec['sample_id']}: image={img_bgr.shape[:2]} vs mask={mask_bgr.shape[:2]}"
            )

        h, w = img_bgr.shape[:2]
        rec["height"] = h
        rec["width"] = w
        tile = rec["parent_tile"]
        per_tile_summary[tile]["num_images"] += 1
        per_tile_summary[tile]["resolutions"].add(f"{w}x{h}")

        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        packed = (
            (mask_rgb[:, :, 0].astype(np.int32) << 16)
            | (mask_rgb[:, :, 1].astype(np.int32) << 8)
            | mask_rgb[:, :, 2].astype(np.int32)
        )
        uniq_codes, counts = np.unique(packed, return_counts=True)

        rec_class_pixels = {name: 0 for name in class_names + ["Unlabeled", "Unknown"]}
        for code, cnt in zip(uniq_codes.tolist(), counts.tolist()):
            rgb = ((code >> 16) & 255, (code >> 8) & 255, code & 255)
            hx = rgb_to_hex(rgb)
            global_color_counts[hx] += cnt
            if hx in known_hex_to_name:
                cname = known_hex_to_name[hx]
                per_tile_summary[tile]["class_pixels"][cname] += cnt
                rec_class_pixels[cname] += cnt
            else:
                unknown_color_files[hx].add(rec["sample_id"])
                per_tile_summary[tile]["class_pixels"]["Unknown"] += cnt
                rec_class_pixels["Unknown"] += cnt

        rec["class_pixels"] = rec_class_pixels

    print("\n=== PER-PARENT-TILE BREAKDOWN ===")
    for tile in parent_tiles:
        info = per_tile_summary[tile]
        res_str = ", ".join(sorted(info["resolutions"]))
        cp = info["class_pixels"]
        present = [c for c in class_names if cp[c] > 0]
        missing = [c for c in class_names if cp[c] == 0]
        print(
            f"  {tile:8s}: {info['num_images']} images | sizes=[{res_str}] | "
            f"present={present} | missing={missing if missing else 'None'}"
        )

    total_pixels = sum(global_color_counts.values())
    print("\n=== MASK COLOR AUDIT ===")
    print(f"Total mask pixels scanned: {total_pixels:,}")
    print("Known expected colors:")
    for hx, cname in known_hex_to_name.items():
        cnt = global_color_counts.get(hx, 0)
        pct = 100.0 * cnt / max(total_pixels, 1)
        print(f"  {cname:12s} {hx}: {cnt:12,d} px ({pct:6.3f}%)")

    unknown_hexes = [hx for hx in global_color_counts if hx not in known_hex_to_name]
    unknown_details: List[Dict[str, Any]] = []
    if not unknown_hexes:
        print("\nUnknown colors found: 0 (100% of mask pixels match the 6 specified HEX colors!)")
    else:
        unk_total = sum(global_color_counts[hx] for hx in unknown_hexes)
        print(
            f"\nUnknown colors found: {len(unknown_hexes)} unique RGB values "
            f"({unk_total:,} px = {100.0 * unk_total / total_pixels:.4f}% of all pixels)"
        )
        for hx in sorted(unknown_hexes, key=lambda k: -global_color_counts[k]):
            rgb_arr = np.array([int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)], dtype=np.float32)
            dists = np.sqrt(np.sum((known_palette_rgbs - rgb_arr[None, :]) ** 2, axis=1))
            best_i = int(np.argmin(dists))
            detail = {
                "hex": hx,
                "rgb": [int(x) for x in rgb_arr.tolist()],
                "pixel_count": int(global_color_counts[hx]),
                "num_files": len(unknown_color_files[hx]),
                "nearest_known_class": known_palette_names[best_i],
                "nearest_rgb_distance": round(float(dists[best_i]), 2),
            }
            unknown_details.append(detail)
        for d in unknown_details[:20]:
            print(
                f"  UNKNOWN {d['hex']} (RGB {d['rgb']}): {d['pixel_count']:,} px in {d['num_files']} files "
                f"| nearest={d['nearest_known_class']} (L2 dist={d['nearest_rgb_distance']})"
            )
        if len(unknown_details) > 20:
            print(f"  ... and {len(unknown_details) - 20} more rare unknown RGB values.")

    # Serialize data_info.json
    serializable_tiles = {}
    for tile, info in per_tile_summary.items():
        serializable_tiles[tile] = {
            "num_images": info["num_images"],
            "resolutions": sorted(info["resolutions"]),
            "class_pixels": info["class_pixels"],
        }

    out_path = PROJECT_ROOT / cfg["data"]["data_info_file"]
    ensure_dir(out_path.parent)
    payload = {
        "kaggle_handle": cfg["data"]["kaggle_handle"],
        "kagglehub_path": str(data_root),
        "dataset_root": str(dataset_root),
        "num_parent_tiles": len(parent_tiles),
        "parent_tiles": parent_tiles,
        "num_images": len(records),
        "total_pixels": int(total_pixels),
        "known_color_counts": {hx: int(global_color_counts.get(hx, 0)) for hx in known_hex_to_name},
        "num_unknown_unique_colors": len(unknown_hexes),
        "unknown_total_pixels": int(sum(global_color_counts[hx] for hx in unknown_hexes)),
        "unknown_colors_top50": unknown_details[:50],
        "dataset_classes_json": dataset_classes_json,
        "per_tile_summary": serializable_tiles,
        "records": records,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved audit report to {out_path}")


if __name__ == "__main__":
    main()
