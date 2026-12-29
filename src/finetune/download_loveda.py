"""Download LoveDA parquet shards from HuggingFace Hub (mrmeepsle/LoveDa) and extract Urban 1024x1024 PNG pairs."""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

# Ensure HF online access for this download script
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.utils import PROJECT_ROOT, ensure_dir


REPO_ID = "mrmeepsle/LoveDa"
SHARDS = [
    ("train", "data/train-00000-of-00009.parquet"),
    ("train", "data/train-00001-of-00009.parquet"),
    ("train", "data/train-00002-of-00009.parquet"),
    ("val", "data/validation-00000-of-00005.parquet"),
    ("val", "data/validation-00001-of-00005.parquet"),
]


def extract_bytes(cell) -> bytes:
    if isinstance(cell, dict) and "bytes" in cell and cell["bytes"] is not None:
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise ValueError(f"Unsupported image cell format: {type(cell)}")


def main() -> None:
    # Clean any partial Zenodo zip
    partial_zip = PROJECT_ROOT / "data" / "loveda" / "Val.zip"
    if partial_zip.exists():
        partial_zip.unlink()

    hf_dir = ensure_dir(PROJECT_ROOT / "data" / "loveda_hf")
    img_out_dir = ensure_dir(PROJECT_ROOT / "data" / "loveda" / "urban_images_png")
    msk_out_dir = ensure_dir(PROJECT_ROOT / "data" / "loveda" / "urban_masks_png")

    # Clear old extracted files if re-running
    for d in (img_out_dir, msk_out_dir):
        for old in d.glob("*.png"):
            old.unlink()

    saved_count = 0
    total_scanned = 0
    uniq_vals = set()
    shapes = set()
    sample_cols = None

    for split_tag, rel_file in SHARDS:
        print(f"Downloading {REPO_ID}/{rel_file} ...", flush=True)
        local_pq = hf_hub_download(
            repo_id=REPO_ID,
            filename=rel_file,
            repo_type="dataset",
            local_dir=str(hf_dir),
        )
        pf = pq.ParquetFile(local_pq)
        cols = pf.schema_arrow.names
        if sample_cols is None:
            sample_cols = cols
            print(f"Parquet top-level columns: {sample_cols}", flush=True)

        # Identify image & mask top-level struct columns
        img_col = next((c for c in cols if "image" in c.lower() or "img" in c.lower()), cols[0])
        msk_col = next((c for c in cols if c != img_col and ("mask" in c.lower() or "label" in c.lower() or "annot" in c.lower())), cols[1])
        meta_col = next((c for c in cols if c not in (img_col, msk_col)), None)

        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            img_list = tbl.column(img_col).to_pylist()
            msk_list = tbl.column(msk_col).to_pylist()
            meta_list = tbl.column(meta_col).to_pylist() if meta_col else [None] * len(img_list)

            for r_i, (img_cell, msk_cell, meta_val) in enumerate(zip(img_list, msk_list, meta_list)):
                total_scanned += 1
                m_bytes = extract_bytes(msk_cell)
                m_arr = np.array(Image.open(io.BytesIO(m_bytes)), dtype=np.uint8)
                if m_arr.ndim == 3:
                    m_arr = m_arr[:, :, 0]

                cell_path = img_cell.get("path", "") if isinstance(img_cell, dict) else ""
                if total_scanned <= 20:
                    uniq_vals.update(np.unique(m_arr).tolist())
                    shapes.add(str(m_arr.shape))
                    if total_scanned <= 5:
                        print(f"  Sample #{total_scanned}: shape={m_arr.shape}, unique={np.unique(m_arr).tolist()}, path={cell_path}, meta={meta_val}", flush=True)

                # Keep urban / building-rich scenes!
                is_urban = False
                if isinstance(cell_path, str) and "urban" in cell_path.lower():
                    is_urban = True
                elif isinstance(meta_val, str) and "urban" in meta_val.lower():
                    is_urban = True
                else:
                    # Fallback: building pixel share >= 4% (LoveDA class 2 = Building)
                    if float((m_arr == 2).mean()) >= 0.04:
                        is_urban = True

                if not is_urban:
                    continue

                i_bytes = extract_bytes(img_cell)
                stem = f"loveda_{split_tag}_{saved_count:04d}"
                (img_out_dir / f"{stem}.png").write_bytes(i_bytes)
                cv2.imwrite(str(msk_out_dir / f"{stem}.png"), m_arr)
                saved_count += 1

        print(f"  After {Path(rel_file).name}: scanned={total_scanned}, saved_urban={saved_count}", flush=True)

    # Remove parquet files after extraction to save ~2 GB disk space
    for p in hf_dir.rglob("*.parquet"):
        try:
            p.unlink()
        except Exception:
            pass

    info = {
        "source": f"HuggingFace {REPO_ID} (5 shards)",
        "parquet_columns": sample_cols,
        "urban_images_dir": str(img_out_dir),
        "urban_masks_dir": str(msk_out_dir),
        "total_scanned": total_scanned,
        "num_urban_images": saved_count,
        "num_urban_masks": saved_count,
        "sample_mask_shapes": sorted(shapes),
        "sample_mask_unique_values": sorted(uniq_vals),
    }
    out_json = PROJECT_ROOT / "cache" / "loveda_info.json"
    ensure_dir(out_json.parent)
    out_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nSaved {saved_count} LoveDA Urban PNG pairs -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
