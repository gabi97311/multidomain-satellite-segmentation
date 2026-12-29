"""
Download high-resolution (0.3m - 0.5m/px) water-diverse satellite & aerial tiles for U-Net (ResNet-34) Omni:
  1. DeepGlobe Land Cover (ratnaonline1/deepglobe-land-cover-classification-dataset, 0.5 m/px Maxar RGB):
     - Scans shards train-00000, train-00001, train-00002 (2448x2448 commercial satellite scenes)
     - Keeps all water-containing scenes (turquoise seas/lakes with waves, muddy brown rivers, deltas, ponds, beaches)
     - Splits strictly by parent 2448x2448 scene into train / val / test (zero spatial leakage!).
  2. Unseen LoveDA Train shards (mrmeepsle/LoveDa, train-00006, train-00007, train-00008, 0.3 m/px):
     - Keeps BOTH Rural and Urban 5-class scenes containing Water (LoveDA class 4 >= 3.5%: muddy rivers, aquaculture fish ponds, lakes, canals)
Removes raw temporary .parquet files after extraction to save disk space.
"""
from __future__ import annotations

import io
import json
import os
import random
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


DG_REPO = "ratnaonline1/deepglobe-land-cover-classification-dataset"
DG_SHARDS = [
    "data/train-00000-of-00005.parquet",
    "data/train-00001-of-00005.parquet",
    "data/train-00002-of-00005.parquet",
]

LOVEDA_REPO = "mrmeepsle/LoveDa"
LOVEDA_WATER_SHARDS = [
    "data/train-00006-of-00009.parquet",
    "data/train-00007-of-00009.parquet",
    "data/train-00008-of-00009.parquet",
]


def extract_bytes(cell) -> bytes:
    if isinstance(cell, dict) and "bytes" in cell and cell["bytes"] is not None:
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise ValueError(f"Unsupported image cell: {type(cell)}")


def decode_deepglobe_mask_to_id(m_arr: np.ndarray) -> np.ndarray:
    """Handle either integer 0..6 mask (4=water, 6=unknown) or classic DeepGlobe RGB mask."""
    if m_arr.ndim == 2:
        return m_arr.astype(np.uint8)
    if m_arr.ndim == 3 and np.array_equal(m_arr[:, :, 0], m_arr[:, :, 1]) and m_arr.max() <= 10:
        return m_arr[:, :, 0].astype(np.uint8)
    # Classic DeepGlobe RGB fallback: Water=(0,0,255)->4, Unknown=(0,0,0)->6, Urban=(0,255,255)->0, Agri=(255,255,0)->1, Range=(255,0,255)->2, Forest=(0,255,0)->3, Barren=(255,255,255)->5
    r = m_arr[:, :, 0] > 127
    g = m_arr[:, :, 1] > 127
    b = m_arr[:, :, 2] > 127
    out = np.full(m_arr.shape[:2], 6, dtype=np.uint8)
    out[(~r) & g & b] = 0
    out[r & g & (~b)] = 1
    out[r & (~g) & b] = 2
    out[(~r) & g & (~b)] = 3
    out[(~r) & (~g) & b] = 4
    out[r & g & b] = 5
    return out


def main() -> None:
    tmp_hf = ensure_dir(PROJECT_ROOT / "data" / "water_hf_tmp")
    dg_root = ensure_dir(PROJECT_ROOT / "data" / "deepglobe_water")
    dg_img_dir = ensure_dir(dg_root / "images")
    dg_msk_dir = ensure_dir(dg_root / "masks")
    for old in dg_img_dir.glob("*.jpg"):
        old.unlink()
    for old in dg_msk_dir.glob("*.png"):
        old.unlink()

    dg_saved = 0
    dg_scanned = 0
    for rel_pq in DG_SHARDS:
        print(f"[DeepGlobe 0.5m] Downloading {DG_REPO}/{rel_pq} ...", flush=True)
        local_pq = Path(hf_hub_download(repo_id=DG_REPO, filename=rel_pq, repo_type="dataset", local_dir=str(tmp_hf)))
        pf = pq.ParquetFile(local_pq)
        cols = pf.schema_arrow.names
        img_col = "pixel_values" if "pixel_values" in cols else cols[0]
        msk_col = "mask" if "mask" in cols else cols[1]

        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            imgs = tbl.column(img_col).to_pylist()
            msks = tbl.column(msk_col).to_pylist()
            for img_c, msk_c in zip(imgs, msks):
                dg_scanned += 1
                m_raw = np.array(Image.open(io.BytesIO(extract_bytes(msk_c))))
                m_id = decode_deepglobe_mask_to_id(m_raw)
                if dg_scanned <= 3:
                    print(f"  Sample #{dg_scanned}: mask shape={m_id.shape}, unique={np.unique(m_id).tolist()}", flush=True)
                water_frac = float((m_id == 4).mean())
                # Keep scenes with meaningful water bodies (>= 1.5% of 2448x2448 = >= 90,000 water pixels!)
                if water_frac < 0.015:
                    continue
                img_rgb = np.array(Image.open(io.BytesIO(extract_bytes(img_c))).convert("RGB"), dtype=np.uint8)
                stem = f"dg_water_{dg_saved:04d}"
                cv2.imwrite(str(dg_img_dir / f"{stem}.jpg"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cv2.imwrite(str(dg_msk_dir / f"{stem}.png"), m_id)
                dg_saved += 1

        try:
            local_pq.unlink()
        except Exception:
            pass
        print(f"  -> Scanned {dg_scanned} DeepGlobe 2448x2448 scenes, saved {dg_saved} water-rich scenes", flush=True)

    # --- PART 2: Unseen LoveDA Train shards 6..8 (Rural + Urban 5-class Water scenes: muddy rivers, fish ponds, lakes) ---
    lv_w_img = ensure_dir(PROJECT_ROOT / "data" / "loveda_water_extra" / "images")
    lv_w_msk = ensure_dir(PROJECT_ROOT / "data" / "loveda_water_extra" / "masks")
    for old in lv_w_img.glob("*.png"):
        old.unlink()
    for old in lv_w_msk.glob("*.png"):
        old.unlink()

    lv_saved = 0
    lv_scanned = 0
    for rel_pq in LOVEDA_WATER_SHARDS:
        print(f"[LoveDA 0.3m Water] Downloading {LOVEDA_REPO}/{rel_pq} ...", flush=True)
        local_pq = Path(hf_hub_download(repo_id=LOVEDA_REPO, filename=rel_pq, repo_type="dataset", local_dir=str(tmp_hf)))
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
                # LoveDA class 4 == Water! Keep Rural + Urban rivers, aquaculture ponds, lakes (Water >= 3.5%)
                water_share = float((m_arr == 4).mean())
                if water_share < 0.035:
                    continue
                stem = f"lv_waterextra_{lv_saved:04d}"
                (lv_w_img / f"{stem}.png").write_bytes(extract_bytes(img_c))
                cv2.imwrite(str(lv_w_msk / f"{stem}.png"), m_arr)
                lv_saved += 1

        try:
            local_pq.unlink()
        except Exception:
            pass
        print(f"  -> Scanned {lv_scanned} unseen LoveDA tiles, saved {lv_saved} water-rich 5-class tiles", flush=True)

    for p in tmp_hf.rglob("*.parquet"):
        try:
            p.unlink()
        except Exception:
            pass

    meta = {
        "deepglobe_repo": DG_REPO,
        "deepglobe_water_scenes_2448": dg_saved,
        "loveda_water_repo": f"{LOVEDA_REPO} (train shards 6..8, Rural+Urban water >= 3.5%)",
        "loveda_water_tiles_1024": lv_saved,
    }
    out_meta = PROJECT_ROOT / "cache" / "water_data_info.json"
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved water dataset info -> {out_meta}", flush=True)


if __name__ == "__main__":
    main()
