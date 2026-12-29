"""Download LandCover.ai via kagglehub into workspace cache and inspect its exact structure and mask values."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import kagglehub
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.utils import PROJECT_ROOT, ensure_dir


def main() -> None:
    os.environ.setdefault("KAGGLEHUB_CACHE", str(PROJECT_ROOT / "data" / "kagglehub_cache"))
    handle = "adrianboguszewski/landcoverai"
    print(f"Downloading / locating {handle} ...", flush=True)
    data_path = Path(kagglehub.dataset_download(handle))
    print(f"LandCover.ai path: {data_path}", flush=True)

    print("\n=== DIRECTORY STRUCTURE (top 2 levels) ===", flush=True)
    for p in sorted(data_path.rglob("*")):
        rel = p.relative_to(data_path)
        if len(rel.parts) <= 2:
            kind = "[DIR] " if p.is_dir() else "[FILE]"
            print(f"  {kind} {rel}", flush=True)

    # Count files per directory
    img_dir = next((p for p in data_path.rglob("*") if p.is_dir() and p.name.lower() == "images"), None)
    msk_dir = next((p for p in data_path.rglob("*") if p.is_dir() and p.name.lower() == "masks"), None)
    out_dir = next((p for p in data_path.rglob("*") if p.is_dir() and p.name.lower() == "output"), None)

    info = {
        "kaggle_handle": handle,
        "data_path": str(data_path),
        "images_dir": str(img_dir) if img_dir else None,
        "masks_dir": str(msk_dir) if msk_dir else None,
        "output_dir": str(out_dir) if out_dir else None,
    }

    if img_dir and msk_dir:
        imgs = sorted(img_dir.glob("*.*"))
        msks = sorted(msk_dir.glob("*.*"))
        print(f"\nFound images/: {len(imgs)} files | masks/: {len(msks)} files", flush=True)
        if msks:
            # Inspect unique values in first 3 masks
            uniq_all = set()
            for mp in msks[:5]:
                m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
                if m is None:
                    m = np.array(Image.open(mp))
                u = np.unique(m).tolist()
                uniq_all.update(u)
                print(f"  Mask {mp.name}: shape={m.shape}, dtype={m.dtype}, unique={u}", flush=True)
            info["sample_mask_unique_values"] = sorted(uniq_all)

    if out_dir:
        out_files = list(out_dir.glob("*.*"))
        print(f"Found pre-sliced output/: {len(out_files)} files", flush=True)

    # Check train.txt / val.txt / test.txt
    for txt_name in ("train.txt", "val.txt", "test.txt"):
        found = list(data_path.rglob(txt_name))
        if found:
            lines = [ln.strip() for ln in found[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            print(f"Found {txt_name}: {len(lines)} lines (sample: {lines[:3]})", flush=True)
            info[txt_name] = str(found[0])

    out_json = PROJECT_ROOT / "cache" / "landcover_info.json"
    ensure_dir(out_json.parent)
    out_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
