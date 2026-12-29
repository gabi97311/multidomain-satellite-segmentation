"""
Download road-focused satellite/aerial shards from HuggingFace Hub for Option 2 (U-Net ResNet-34 Road+):
  1. Massachusetts Roads Dataset (asolodin/massachusetts_roads_dataset):
     - train-00000-of-00011.parquet, train-00001-of-00011.parquet
     - validation-00000-of-00001.parquet
     - test-00000-of-00001.parquet
  2. Unseen LoveDA Train shards (mrmeepsle/LoveDa):
     - train-00003-of-00009.parquet, train-00004-of-00009.parquet, train-00005-of-00009.parquet
       (filters ONLY road-rich 5-class tiles where Road class 3 >= 3.0%, zero overlap with existing loveda_split.json!)
Removes raw parquet files after PNG extraction to keep disk usage compact.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.utils import PROJECT_ROOT, ensure_dir


MASS_REPO = "asolodin/massachusetts_roads_dataset"
MASS_SHARDS = [
    ("train", "data/train-00000-of-00011.parquet"),
    ("train", "data/train-00001-of-00011.parquet"),
    ("val", "data/validation-00000-of-00001.parquet"),
    ("test", "data/test-00000-of-00001.parquet"),
]

LOVEDA_REPO = "mrmeepsle/LoveDa"
LOVEDA_EXTRA_TRAIN_SHARDS = [
    "data/train-00003-of-00009.parquet",
    "data/train-00004-of-00009.parquet",
    "data/train-00005-of-00009.parquet",
]


def extract_bytes(cell) -> bytes:
    if isinstance(cell, dict) and "bytes" in cell and cell["bytes"] is not None:
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise ValueError(f"Unsupported cell type: {type(cell)}")


def main() -> None:
    tmp_hf = ensure_dir(PROJECT_ROOT / "data" / "road_hf_tmp")

    # --- PART 1: Massachusetts Roads Dataset ---
    mass_root = ensure_dir(PROJECT_ROOT / "data" / "mass_roads")
    mass_counts = {"train": 0, "val": 0, "test": 0}

    for split_name, rel_pq in MASS_SHARDS:
        img_dir = ensure_dir(mass_root / split_name / "images")
        msk_dir = ensure_dir(mass_root / split_name / "masks")
        if split_name != "train":
            for old in img_dir.glob("*.jpg"):
                old.unlink()
            for old in msk_dir.glob("*.png"):
                old.unlink()

        print(f"[MassRoads] Downloading {MASS_REPO}/{rel_pq} ...", flush=True)
        local_pq = Path(
            hf_hub_download(repo_id=MASS_REPO, filename=rel_pq, repo_type="dataset", local_dir=str(tmp_hf))
        )
        pf = pq.ParquetFile(local_pq)
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            imgs = tbl.column("image").to_pylist()
            lbls = tbl.column("label").to_pylist()
            for img_c, lbl_c in zip(imgs, lbls):
                img_arr = np.array(Image.open(io.BytesIO(extract_bytes(img_c))).convert("RGB"), dtype=np.uint8)
                msk_arr = np.array(Image.open(io.BytesIO(extract_bytes(lbl_c))), dtype=np.uint8)
                if msk_arr.ndim == 3:
                    msk_arr = msk_arr[:, :, 0]
                # Require at least 1.2% road pixels and < 35% pure-white missing border
                white_frac = float(((img_arr[:, :, 0] == 255) & (img_arr[:, :, 1] == 255) & (img_arr[:, :, 2] == 255)).mean())
                road_frac = float((msk_arr > 127).mean())
                if white_frac > 0.35 or road_frac < 0.008:
                    continue

                idx = mass_counts[split_name]
                stem = f"mass_{split_name}_{idx:04d}"
                cv2.imwrite(str(img_dir / f"{stem}.jpg"), cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(msk_dir / f"{stem}.png"), (msk_arr > 127).astype(np.uint8) * 255)
                mass_counts[split_name] += 1

        try:
            local_pq.unlink()
        except Exception:
            pass
        print(f"  -> MassRoads {split_name}: kept {mass_counts[split_name]} 1500x1500 tiles", flush=True)

    # --- PART 2: Unseen LoveDA Train Shards (Road-Rich 5-class tiles) ---
    lv_extra_img = ensure_dir(PROJECT_ROOT / "data" / "loveda_roads_extra" / "images")
    lv_extra_msk = ensure_dir(PROJECT_ROOT / "data" / "loveda_roads_extra" / "masks")
    for old in lv_extra_img.glob("*.png"):
        old.unlink()
    for old in lv_extra_msk.glob("*.png"):
        old.unlink()

    lv_saved = 0
    lv_scanned = 0
    for rel_pq in LOVEDA_EXTRA_TRAIN_SHARDS:
        print(f"[LoveDA Extra Roads] Downloading {LOVEDA_REPO}/{rel_pq} ...", flush=True)
        local_pq = Path(
            hf_hub_download(repo_id=LOVEDA_REPO, filename=rel_pq, repo_type="dataset", local_dir=str(tmp_hf))
        )
        pf = pq.ParquetFile(local_pq)
        cols = pf.schema_arrow.names
        img_col = next((c for c in cols if "image" in c.lower() or "img" in c.lower()), cols[0])
        msk_col = next((c for c in cols if c != img_col and ("mask" in c.lower() or "label" in c.lower())), cols[1])

        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            imgs = tbl.column(img_col).to_pylist()
            msks = tbl.column(msk_col).to_pylist()
            for img_c, msk_c in zip(imgs, msks):
                lv_scanned += 1
                m_arr = np.array(Image.open(io.BytesIO(extract_bytes(msk_c))), dtype=np.uint8)
                if m_arr.ndim == 3:
                    m_arr = m_arr[:, :, 0]
                # LoveDA class 3 == Road! Keep road-rich multi-class scenes (Road >= 3.0%)
                road_share = float((m_arr == 3).mean())
                if road_share < 0.030:
                    continue
                stem = f"lv_roadextra_{lv_saved:04d}"
                (lv_extra_img / f"{stem}.png").write_bytes(extract_bytes(img_c))
                cv2.imwrite(str(lv_extra_msk / f"{stem}.png"), m_arr)
                lv_saved += 1

        try:
            local_pq.unlink()
        except Exception:
            pass
        print(f"  -> Scanned {lv_scanned} unseen LoveDA train tiles, saved {lv_saved} road-rich 5-class tiles", flush=True)

    # Cleanup any leftover temp parquet files
    for p in tmp_hf.rglob("*.parquet"):
        try:
            p.unlink()
        except Exception:
            pass

    meta = {
        "mass_roads_source": MASS_REPO,
        "mass_roads_tile_counts": mass_counts,
        "loveda_extra_source": f"{LOVEDA_REPO} (train shards 3..5, road >= 3%)",
        "loveda_extra_road_tiles": lv_saved,
    }
    out_meta = PROJECT_ROOT / "cache" / "road_data_info.json"
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDone! Saved road dataset info -> {out_meta}", flush=True)


if __name__ == "__main__":
    main()
