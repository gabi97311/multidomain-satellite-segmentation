"""
FastAPI backend & static React UI host for Dubai MBRSC Aerial/Satellite Semantic Segmentation.
Routes:
- GET  /                                 -> React SPA (from frontend/dist) or fallback built-in UI
- GET  /api/models                       -> List all 8 trained DL (.pt) and ML (.joblib) models
- GET  /api/presets                      -> 4 ready-to-click untouched Test tiles (Tile 1)
- GET  /api/presets/{sample_id}/image    -> Serve preset image
- POST /api/segment                      -> Segment uploaded file OR preset_id -> JSON (orig/mask/overlay base64 + stats)
- POST /api/compare                      -> A/B comparison of 2 models on same uploaded file OR preset_id
- POST /segment/image                    -> Direct binary PNG route (mode = overlay | mask | side_by_side)
- GET  /api/results                      -> Benchmark table from results.csv + ablation winners + dataset summary
- GET  /api/figures                      -> Grouped list of all EDA / ML / Ablation / Eval / XAI figures
- GET  /docs                             -> Built-in Swagger UI
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from src.core.features import extract_pixel_features
from src.core.models import build_model, uses_imagenet_normalization
from src.core.utils import PROJECT_ROOT, decode_mask_to_rgb, get_class_definitions, load_config


app = FastAPI(
    title="Dubai MBRSC Aerial & Satellite Segmentation API",
    description="Upload a satellite or aerial RGB image and receive multi-class semantic segmentation.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CFG = load_config()
CLASS_NAMES, _, IDX_TO_RGB = get_class_definitions(CFG)
CLASSES_CFG = CFG["data"]["classes"]
CLASS_HEX = [
    (CLASSES_CFG[i] if i in CLASSES_CFG else CLASSES_CFG[str(i)])["hex"]
    for i in range(len(CLASS_NAMES))
]
PATCH_SIZE = int(CFG["data"]["patch_size"])
NUM_CLASSES = int(CFG["data"]["num_classes"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Mount project figures directory so React gallery can load all PNGs directly
FIGURES_DIR = PROJECT_ROOT / CFG["outputs"]["figures_dir"]
if FIGURES_DIR.exists():
    app.mount("/static/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend_assets")

UPLOADS_DIR = PROJECT_ROOT / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_INDEX = UPLOADS_DIR / "history.json"


def _load_uploads_history() -> List[Dict[str, Any]]:
    if not UPLOADS_INDEX.exists():
        return []
    try:
        items = json.loads(UPLOADS_INDEX.read_text(encoding="utf-8"))
        return [it for it in items if (UPLOADS_DIR / f"{it['upload_id']}.png").exists()]
    except Exception:
        return []


def _save_uploads_history(items: List[Dict[str, Any]]) -> None:
    UPLOADS_INDEX.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def persist_uploaded_image(raw_bytes: bytes, filename: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode and persistently save any uploaded satellite photo to uploads/ with SHA-1 deduplication."""
    img_rgb = decode_uploaded_image(raw_bytes)
    content_hash = hashlib.sha1(raw_bytes).hexdigest()[:10]
    upload_id = f"up_{content_hash}"
    out_path = UPLOADS_DIR / f"{upload_id}.png"
    if not out_path.exists():
        Image.fromarray(img_rgb).save(out_path, format="PNG")

    safe_name = Path(filename or "satellite.png").name
    record = {
        "upload_id": upload_id,
        "filename": safe_name,
        "width": int(img_rgb.shape[1]),
        "height": int(img_rgb.shape[0]),
        "uploaded_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_url": f"/api/uploads/{upload_id}/image",
    }
    history = [it for it in _load_uploads_history() if it["upload_id"] != upload_id]
    history.insert(0, record)
    _save_uploads_history(history[:50])
    return img_rgb, record

# In-memory cache: key -> (mtime, model_object, meta_dict)
_MODEL_CACHE: Dict[str, Tuple[float, Any, Dict[str, Any]]] = {}


def _load_train_stats() -> Dict[str, Any]:
    stats_path = PROJECT_ROOT / CFG["data"]["stats_file"]
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "train_rgb_mean": [0.520034, 0.530511, 0.543186],
        "train_rgb_std": [0.296526, 0.303952, 0.321526],
        "imagenet_rgb_mean": [0.485, 0.456, 0.406],
        "imagenet_rgb_std": [0.229, 0.224, 0.225],
    }


def _load_test_presets() -> List[Dict[str, Any]]:
    """Return up to 4 representative untouched Test samples from split.json."""
    split_path = PROJECT_ROOT / CFG["data"]["split_file"]
    if not split_path.exists():
        return []
    with open(split_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    test_samples = split_data.get("samples", {}).get("test", [])
    # Pick 4 evenly spread images across Tile 1 (indices 0, 2, 5, 8)
    idxs = [0, 2, 5, 8]
    chosen = []
    for i in idxs:
        if i < len(test_samples):
            s = test_samples[i]
            if Path(s["image_path"]).exists():
                chosen.append(s)
    return chosen


def discover_available_models() -> Dict[str, Dict[str, Any]]:
    """Dynamically discover all trained DL checkpoints (Pro, Universal, Dubai) and ML pipelines."""
    available: Dict[str, Dict[str, Any]] = {}

    # 000. Check 5th-gen Omni model (Buildings + Roads + High-Res Diverse Water: Dubai + LC + LoveDA + MassRoads + DeepGlobe Water)
    om_json = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "omni_results.json"
    if om_json.exists():
        try:
            with open(om_json, "r", encoding="utf-8") as f:
                om_rec = json.load(f)
            om_ckpt = PROJECT_ROOT / om_rec["checkpoint_path"]
            if om_ckpt.exists():
                om_3d = float(om_rec.get("macro_3domain_mIoU", 0.0))
                om_w4 = float(om_rec.get("macro_4domain_water_iou", 0.0))
                om_test = float(om_rec.get("domains", {}).get("dubai", {}).get("mIoU", 0.0))
                available["dl_resnet34_omni"] = {
                    "key": "dl_resnet34_omni",
                    "display_name": f"U-Net (ResNet-34) Omni [6-Domain Bldg+Road+Water, mIoU={om_3d:.3f}, Water={om_w4:.3f}]",
                    "short_name": "U-Net (ResNet-34) Omni",
                    "kind": "dl",
                    "arch": "resnet34_unet",
                    "path": om_ckpt,
                    "val_mIoU": float(om_rec.get("best_tri_val_mIoU", om_3d)),
                    "test_mIoU": om_test,
                    "use_macro_water": True,
                }
        except Exception:
            pass

    # 00. Check Option 2 (4th-gen Road+ model: Dubai + LandCover + LoveDA + Massachusetts Roads)
    rp_json = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "roadplus_results.json"
    if rp_json.exists():
        try:
            with open(rp_json, "r", encoding="utf-8") as f:
                rp_rec = json.load(f)
            rp_ckpt = PROJECT_ROOT / rp_rec["checkpoint_path"]
            if rp_ckpt.exists():
                rp_val = float(rp_rec.get("best_tri_val_mIoU", 0.0))
                rp_test = float(rp_rec.get("domains", {}).get("dubai", {}).get("mIoU", 0.0))
                rp_road4 = float(rp_rec.get("macro_4domain_road_iou", 0.0))
                available["dl_resnet34_roadplus"] = {
                    "key": "dl_resnet34_roadplus",
                    "display_name": f"U-Net (ResNet-34) Road+ [4-Domain Roads, RoadIoU={rp_road4:.3f}]",
                    "short_name": "U-Net (ResNet-34) Road+",
                    "kind": "dl",
                    "arch": "resnet34_unet",
                    "path": rp_ckpt,
                    "val_mIoU": rp_val,
                    "test_mIoU": rp_test,
                }
        except Exception:
            pass

    # 0a-tta. Check Option 1 (Pro + D4-TTA + Val-Calibrated Road Prior) as a separate selectable model
    pro_tta_json = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "pro_tta_results.json"
    if pro_tta_json.exists():
        try:
            with open(pro_tta_json, "r", encoding="utf-8") as f:
                pt_rec = json.load(f)
            pt_ckpt = PROJECT_ROOT / pt_rec["base_checkpoint_path"]
            if pt_ckpt.exists():
                pt_val = float(pt_rec.get("dubai_val_mIoU", 0.0))
                pt_test = float(pt_rec.get("domains", {}).get("dubai", {}).get("mIoU", 0.0))
                available["dl_resnet34_pro_tta"] = {
                    "key": "dl_resnet34_pro_tta",
                    "display_name": f"U-Net (ResNet-34) Pro + TTA [8x D4 + Road Prior, 3-Dom={pt_rec.get('macro_3domain_mIoU', 0.660):.3f}]",
                    "short_name": "U-Net (ResNet-34) Pro + TTA",
                    "kind": "dl",
                    "arch": "resnet34_unet",
                    "path": pt_ckpt,
                    "val_mIoU": pt_val,
                    "test_mIoU": pt_test,
                    "use_tta": True,
                    "n_views": int(pt_rec.get("n_views", 8)),
                    "road_logit_boost": float(pt_rec.get("road_logit_boost", 0.45)),
                }
        except Exception:
            pass

    # 0a. Check Tri-Domain Pro (Dubai + LandCover.ai + LoveDA Urban) ResNet-34 U-Net (UNTOUCHED)
    pro_json = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "pro_results.json"
    if pro_json.exists():
        try:
            with open(pro_json, "r", encoding="utf-8") as f:
                p_rec = json.load(f)
            p_ckpt = PROJECT_ROOT / p_rec["checkpoint_path"]
            if p_ckpt.exists():
                tri_val = float(p_rec.get("best_tri_val_mIoU", 0.0))
                d_test = float(p_rec.get("pro_dubai_test_metrics", {}).get("mIoU", 0.0))
                available["dl_resnet34_pro"] = {
                    "key": "dl_resnet34_pro",
                    "display_name": f"U-Net (ResNet-34) Pro [Dubai+LC+LoveDA, Val={tri_val:.3f}]",
                    "short_name": "U-Net (ResNet-34) Pro",
                    "kind": "dl",
                    "arch": "resnet34_unet",
                    "path": p_ckpt,
                    "val_mIoU": tri_val,
                    "test_mIoU": d_test,
                }
        except Exception:
            pass

    # 0b. Check Universal (Dubai + LandCover.ai) joint fine-tuned ResNet-34 U-Net
    univ_json = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "universal_results.json"
    if univ_json.exists():
        try:
            with open(univ_json, "r", encoding="utf-8") as f:
                u_rec = json.load(f)
            u_ckpt = PROJECT_ROOT / u_rec["checkpoint_path"]
            if u_ckpt.exists():
                comb_val = float(u_rec.get("best_combined_val_mIoU", 0.0))
                d_test = float(u_rec.get("universal_dubai_test_metrics", {}).get("mIoU", 0.0))
                available["dl_resnet34_universal"] = {
                    "key": "dl_resnet34_universal",
                    "display_name": f"U-Net (ResNet-34) Universal [Dubai+LandCover, Val={comb_val:.3f}]",
                    "short_name": "U-Net (ResNet-34) Universal",
                    "kind": "dl",
                    "arch": "resnet34_unet",
                    "path": u_ckpt,
                    "val_mIoU": comb_val,
                    "test_mIoU": d_test,
                }
        except Exception:
            pass

    reg_path = PROJECT_ROOT / CFG["dl"]["registry_file"]
    if reg_path.exists():
        try:
            with open(reg_path, "r", encoding="utf-8") as f:
                reg = json.load(f)
            aliases = reg.get("aliases", {})
            runs = reg.get("runs_by_hash", {})
            for key in ["dl_resnet34_unet", "dl_se_unet", "dl_custom_unet", "dl_pixel_mlp"]:
                h = aliases.get(key)
                if h and h in runs:
                    rec = runs[h]
                    ckpt_path = PROJECT_ROOT / rec["checkpoint_path"]
                    if ckpt_path.exists():
                        available[key] = {
                            "key": key,
                            "display_name": f"{rec['display_name']} [DL, Val mIoU={rec['best_val_mIoU']:.3f}]",
                            "short_name": rec["display_name"],
                            "kind": "dl",
                            "arch": rec["arch"],
                            "path": ckpt_path,
                            "val_mIoU": float(rec.get("best_val_mIoU", 0.0)),
                            "test_mIoU": float(rec.get("test_metrics", {}).get("mIoU", 0.0)),
                        }
        except Exception:
            pass

    ml_dir = PROJECT_ROOT / CFG["ml"]["models_dir"]
    ml_summary_path = ml_dir / "ml_results.json"
    ml_scores: Dict[str, Tuple[float, float]] = {}
    if ml_summary_path.exists():
        try:
            with open(ml_summary_path, "r", encoding="utf-8") as f:
                ml_data = json.load(f)
            for mk, mrec in ml_data.get("models", {}).items():
                ml_scores[mk] = (
                    float(mrec.get("val_metrics", {}).get("mIoU", 0.0)),
                    float(mrec.get("test_metrics", {}).get("mIoU", 0.0)),
                )
        except Exception:
            pass

    ml_names = {
        "ml_lightgbm": "LightGBM (Optuna 30)",
        "ml_rf": "Random Forest",
        "ml_logreg": "Logistic Regression",
        "ml_dummy": "Dummy Baseline",
    }
    for mk, label in ml_names.items():
        jpath = ml_dir / f"{mk}.joblib"
        if jpath.exists():
            v_sc, t_sc = ml_scores.get(mk, (0.0, 0.0))
            available[mk] = {
                "key": mk,
                "display_name": f"{label} [ML, Val mIoU={v_sc:.3f}]",
                "short_name": label,
                "kind": "ml",
                "path": jpath,
                "val_mIoU": v_sc,
                "test_mIoU": t_sc,
            }

    return available


def pick_and_load_model(requested_key: str = "auto") -> Tuple[str, Any, Dict[str, Any]]:
    """Select requested (or best available) model and hot-load with mtime caching."""
    available = discover_available_models()
    if not available:
        raise HTTPException(status_code=503, detail="No trained models found yet.")

    if requested_key == "auto" or not requested_key:
        dl_keys = [k for k, v in available.items() if v["kind"] == "dl"]
        if "dl_resnet34_omni" in available:
            chosen_key = "dl_resnet34_omni"
        elif "dl_resnet34_pro" in available:
            chosen_key = "dl_resnet34_pro"
        elif "dl_resnet34_universal" in available:
            chosen_key = "dl_resnet34_universal"
        elif "dl_resnet34_unet" in available:
            chosen_key = "dl_resnet34_unet"
        elif dl_keys:
            chosen_key = max(dl_keys, key=lambda k: available[k]["val_mIoU"])
        else:
            chosen_key = max(available.keys(), key=lambda k: available[k]["val_mIoU"])
    else:
        if requested_key not in available:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{requested_key}' not found. Available: {list(available.keys())}",
            )
        chosen_key = requested_key

    meta = available[chosen_key]
    fpath: Path = meta["path"]
    mtime = fpath.stat().st_mtime

    cached = _MODEL_CACHE.get(chosen_key)
    if cached is not None and cached[0] == mtime:
        return chosen_key, cached[1], meta

    if meta["kind"] == "dl":
        model = build_model(meta["arch"], num_classes=NUM_CLASSES).to(DEVICE)
        ckpt = torch.load(fpath, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _MODEL_CACHE[chosen_key] = (mtime, model, meta)
        return chosen_key, model, meta
    else:
        pipe = joblib.load(fpath)
        _MODEL_CACHE[chosen_key] = (mtime, pipe, meta)
        return chosen_key, pipe, meta


def _make_hann_window_2d(patch_size: int = 512) -> np.ndarray:
    w1d = np.hanning(patch_size + 2)[1:-1].astype(np.float32)
    w1d = np.clip(w1d, 0.15, 1.0)
    return np.outer(w1d, w1d)[np.newaxis, :, :]


@torch.no_grad()
def predict_dl_tta_roadboost(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    arch: str,
    n_views: int = 8,
    road_logit_boost: float = 0.45,
) -> np.ndarray:
    """Hann-window overlap-tiled D4 (8-view) TTA + Validation-calibrated Road logit prior."""
    stats = _load_train_stats()
    use_imnet = uses_imagenet_normalization(arch)
    mean = np.array(
        stats["imagenet_rgb_mean"] if use_imnet else stats["train_rgb_mean"], dtype=np.float32
    ).reshape(1, 1, 3)
    std = np.array(
        stats["imagenet_rgb_std"] if use_imnet else stats["train_rgb_std"], dtype=np.float32
    ).reshape(1, 1, 3)

    h, w, _ = img_rgb.shape
    pad_h = max(0, PATCH_SIZE - h)
    pad_w = max(0, PATCH_SIZE - w)
    work = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101) if (pad_h > 0 or pad_w > 0) else img_rgb

    hp, wp, _ = work.shape
    stride = PATCH_SIZE // 2
    ys = sorted(set(list(range(0, hp - PATCH_SIZE + 1, stride)) + [hp - PATCH_SIZE]))
    xs = sorted(set(list(range(0, wp - PATCH_SIZE + 1, stride)) + [wp - PATCH_SIZE]))

    norm = (work.astype(np.float32) / 255.0 - mean) / std
    coords: List[Tuple[int, int]] = []
    patches: List[np.ndarray] = []
    for y0 in ys:
        for x0 in xs:
            coords.append((y0, x0))
            patches.append(norm[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].transpose(2, 0, 1))

    win = _make_hann_window_2d(PATCH_SIZE)
    logit_acc = np.zeros((NUM_CLASSES, hp, wp), dtype=np.float32)
    weight_acc = np.zeros((1, hp, wp), dtype=np.float32)

    batch_size = 6
    use_amp = DEVICE.type == "cuda"
    for start in range(0, len(patches), batch_size):
        b_np = np.stack(patches[start : start + batch_size], axis=0)
        x = torch.from_numpy(np.ascontiguousarray(b_np)).to(DEVICE)
        logits_sum = None
        for k in range(min(4, n_views)):
            xk = torch.rot90(x, k=k, dims=(2, 3)) if k > 0 else x
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(xk).float()
            if k > 0:
                out = torch.rot90(out, k=-k, dims=(2, 3))
            logits_sum = out if logits_sum is None else (logits_sum + out)
        if n_views > 4:
            xf = torch.flip(x, dims=(3,))
            for k in range(min(4, n_views - 4)):
                xk = torch.rot90(xf, k=k, dims=(2, 3)) if k > 0 else xf
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    out = model(xk).float()
                if k > 0:
                    out = torch.rot90(out, k=-k, dims=(2, 3))
                out = torch.flip(out, dims=(3,))
                logits_sum = logits_sum + out
        b_logits = (logits_sum / float(min(n_views, 8))).cpu().numpy()
        for idx_in_b, (y0, x0) in enumerate(coords[start : start + batch_size]):
            logit_acc[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] += b_logits[idx_in_b] * win
            weight_acc[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] += win

    avg_logits = logit_acc / np.maximum(weight_acc, 1e-6)
    if road_logit_boost != 0.0:
        avg_logits[2] += float(road_logit_boost)
    pred = np.argmax(avg_logits, axis=0).astype(np.uint8)
    return pred[:h, :w]


@torch.no_grad()
def predict_dl_smooth(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    arch: str,
    use_macro_water: bool = False,
) -> np.ndarray:
    """Overlap-tiled (stride=256, patch=512) softmax blending (+ optional validation-calibrated macro water gate for Omni)."""
    stats = _load_train_stats()
    use_imnet = uses_imagenet_normalization(arch)
    mean = np.array(
        stats["imagenet_rgb_mean"] if use_imnet else stats["train_rgb_mean"], dtype=np.float32
    ).reshape(1, 1, 3)
    std = np.array(
        stats["imagenet_rgb_std"] if use_imnet else stats["train_rgb_std"], dtype=np.float32
    ).reshape(1, 1, 3)

    h, w, _ = img_rgb.shape
    pad_h = max(0, PATCH_SIZE - h)
    pad_w = max(0, PATCH_SIZE - w)
    if pad_h > 0 or pad_w > 0:
        work = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        work = img_rgb

    hp, wp, _ = work.shape
    stride = PATCH_SIZE // 2
    ys = sorted(set(list(range(0, hp - PATCH_SIZE + 1, stride)) + [hp - PATCH_SIZE]))
    xs = sorted(set(list(range(0, wp - PATCH_SIZE + 1, stride)) + [wp - PATCH_SIZE]))

    norm = (work.astype(np.float32) / 255.0 - mean) / std
    coords: List[Tuple[int, int]] = []
    patches: List[np.ndarray] = []
    for y0 in ys:
        for x0 in xs:
            coords.append((y0, x0))
            patches.append(norm[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].transpose(2, 0, 1))

    prob_acc = np.zeros((NUM_CLASSES, hp, wp), dtype=np.float32)
    count_acc = np.zeros((1, hp, wp), dtype=np.float32)

    batch_size = 6
    use_amp = DEVICE.type == "cuda"
    for start in range(0, len(patches), batch_size):
        b_np = np.stack(patches[start : start + batch_size], axis=0)
        b_t = torch.from_numpy(np.ascontiguousarray(b_np)).to(DEVICE)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(b_t)
            probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        for idx_in_b, (y0, x0) in enumerate(coords[start : start + batch_size]):
            prob_acc[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] += probs[idx_in_b]
            count_acc[:, y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] += 1.0

    local_probs = (prob_acc / np.maximum(count_acc, 1.0))[:, :h, :w]
    pred = np.argmax(local_probs, axis=0).astype(np.uint8)

    if use_macro_water:
        # Validation-calibrated (ms=152, th=0.40) macro river/lake pass: captures wide muddy rivers & wave-textured lakes
        # while strictly protecting local Building(0), Road(2), and Vegetation(3) predictions!
        sm = cv2.resize(img_rgb, (152, 152), interpolation=cv2.INTER_AREA)
        up = cv2.resize(sm, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
        xt = torch.from_numpy(np.ascontiguousarray(((up.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)))[None].to(DEVICE)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            pm = F.softmax(model(xt).float(), dim=1)[0, 4].cpu().numpy()
        macro_w = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
        water_gate = (macro_w >= 0.40) & (local_probs[0] < 0.30) & (local_probs[2] < 0.30) & (local_probs[3] < 0.40)
        pred[water_gate & (pred == 1)] = 4

    return pred


def predict_ml_image(pipe: Any, img_rgb: np.ndarray) -> np.ndarray:
    feats = extract_pixel_features(img_rgb)
    h, w, f = feats.shape
    preds = pipe.predict(feats.reshape(-1, f))
    return preds.reshape(h, w).astype(np.uint8)


def decode_uploaded_image(raw_bytes: bytes, max_side: int = 2048) -> np.ndarray:
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    img_rgb = np.array(pil_img, dtype=np.uint8)
    h, w, _ = img_rgb.shape
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_rgb


def encode_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


def encode_png_data_uri(img_rgb: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png_bytes(img_rgb)).decode("ascii")


def run_single_model_on_rgb(img_rgb: np.ndarray, model_key: str, alpha: float = 0.45) -> Dict[str, Any]:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    chosen_key, model_obj, meta = pick_and_load_model(model_key)

    if DEVICE.type == "cuda" and meta["kind"] == "dl":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if meta["kind"] == "dl":
        if meta.get("use_tta"):
            pred_idx = predict_dl_tta_roadboost(
                model_obj,
                img_rgb,
                arch=meta["arch"],
                n_views=int(meta.get("n_views", 8)),
                road_logit_boost=float(meta.get("road_logit_boost", 0.45)),
            )
        else:
            pred_idx = predict_dl_smooth(
                model_obj,
                img_rgb,
                arch=meta["arch"],
                use_macro_water=bool(meta.get("use_macro_water", False)),
            )
    else:
        pred_idx = predict_ml_image(model_obj, img_rgb)

    if DEVICE.type == "cuda" and meta["kind"] == "dl":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mask_rgb = decode_mask_to_rgb(pred_idx, IDX_TO_RGB)
    overlay_rgb = cv2.addWeighted(img_rgb, 1.0 - alpha, mask_rgb, alpha, 0)
    sep = np.full((img_rgb.shape[0], 6, 3), 255, dtype=np.uint8)
    side_by_side_rgb = np.concatenate([img_rgb, sep, mask_rgb, sep, overlay_rgb], axis=1)

    total_px = int(pred_idx.size)
    counts = np.bincount(pred_idx.reshape(-1), minlength=NUM_CLASSES)
    breakdown = []
    for i, cname in enumerate(CLASS_NAMES):
        px = int(counts[i])
        breakdown.append(
            {
                "class_id": i,
                "name": cname,
                "hex": CLASS_HEX[i],
                "rgb": list(IDX_TO_RGB[i]),
                "pixels": px,
                "percent": round(100.0 * px / max(total_px, 1), 2),
            }
        )

    return {
        "model_key": chosen_key,
        "model_display_name": meta["display_name"],
        "model_short_name": meta["short_name"],
        "kind": meta["kind"],
        "device": "CUDA (RTX 4050)" if (meta["kind"] == "dl" and DEVICE.type == "cuda") else "CPU (12 threads)",
        "width": int(img_rgb.shape[1]),
        "height": int(img_rgb.shape[0]),
        "inference_ms": round(elapsed_ms, 1),
        "class_breakdown": breakdown,
        "img_rgb": img_rgb,
        "mask_rgb": mask_rgb,
        "overlay_rgb": overlay_rgb,
        "side_by_side_rgb": side_by_side_rgb,
    }


async def _resolve_input_rgb(
    file: Optional[UploadFile],
    preset_id: Optional[str],
    upload_id: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    if file is not None:
        raw = await file.read()
        if raw:
            return persist_uploaded_image(raw, file.filename or "satellite.png")
    if upload_id:
        img_path = UPLOADS_DIR / f"{upload_id}.png"
        if not img_path.exists():
            raise HTTPException(status_code=404, detail=f"Saved upload '{upload_id}' not found.")
        return decode_uploaded_image(img_path.read_bytes()), None
    if preset_id:
        presets = {p["sample_id"]: p for p in _load_test_presets()}
        if preset_id not in presets:
            raise HTTPException(status_code=404, detail=f"Preset '{preset_id}' not found.")
        raw = Path(presets[preset_id]["image_path"]).read_bytes()
        return decode_uploaded_image(raw), None
    raise HTTPException(status_code=400, detail="Provide an uploaded `file`, `upload_id`, or `preset_id`.")


# ---------------- API ENDPOINTS ----------------


@app.get("/api/uploads")
def list_uploads() -> Dict[str, Any]:
    """List all persistently saved user-uploaded satellite photos (newest first)."""
    return {"uploads": _load_uploads_history()}


@app.post("/api/uploads")
async def create_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload and save a satellite photo once to uploads/ so it can be reused across all 9 models."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    _, rec = persist_uploaded_image(raw, file.filename or "satellite.png")
    return rec


@app.get("/api/uploads/{upload_id}/image")
def get_upload_image(upload_id: str) -> Response:
    img_path = UPLOADS_DIR / f"{upload_id}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Upload not found.")
    return FileResponse(img_path, media_type="image/png")


@app.delete("/api/uploads/{upload_id}")
def delete_upload(upload_id: str) -> Dict[str, Any]:
    img_path = UPLOADS_DIR / f"{upload_id}.png"
    if img_path.exists():
        img_path.unlink()
    history = [it for it in _load_uploads_history() if it["upload_id"] != upload_id]
    _save_uploads_history(history)
    return {"deleted": upload_id, "remaining": len(history)}


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    avail = discover_available_models()
    return {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "classes": [
            {"id": i, "name": CLASS_NAMES[i], "hex": CLASS_HEX[i], "rgb": list(IDX_TO_RGB[i])}
            for i in range(len(CLASS_NAMES))
        ],
        "models": [
            {
                "key": v["key"],
                "display_name": v["display_name"],
                "short_name": v["short_name"],
                "kind": v["kind"],
                "val_mIoU": round(v["val_mIoU"], 4),
                "test_mIoU": round(v["test_mIoU"], 4),
            }
            for v in avail.values()
        ],
    }


@app.get("/api/presets")
def list_presets() -> Dict[str, Any]:
    presets = _load_test_presets()
    return {
        "presets": [
            {
                "sample_id": p["sample_id"],
                "parent_tile": p["parent_tile"],
                "width": p["width"],
                "height": p["height"],
                "label": f"Dubai Test #{idx + 1} ({p['width']}x{p['height']})",
                "image_url": f"/api/presets/{p['sample_id']}/image",
            }
            for idx, p in enumerate(presets)
        ]
    }


@app.get("/api/presets/{sample_id}/image")
def get_preset_image(sample_id: str) -> Response:
    presets = {p["sample_id"]: p for p in _load_test_presets()}
    if sample_id not in presets:
        raise HTTPException(status_code=404, detail="Preset not found.")
    return FileResponse(presets[sample_id]["image_path"])


@app.post("/api/segment")
async def api_segment(
    file: Optional[UploadFile] = File(None),
    preset_id: Optional[str] = Form(None),
    upload_id: Optional[str] = Form(None),
    model_key: str = Form("auto"),
    alpha: float = Form(0.45),
) -> Dict[str, Any]:
    img_rgb, saved_upload = await _resolve_input_rgb(file, preset_id, upload_id)
    res = run_single_model_on_rgb(img_rgb, model_key=model_key, alpha=alpha)
    return {
        "model_key": res["model_key"],
        "model_display_name": res["model_display_name"],
        "model_short_name": res["model_short_name"],
        "kind": res["kind"],
        "device": res["device"],
        "width": res["width"],
        "height": res["height"],
        "inference_ms": res["inference_ms"],
        "class_breakdown": res["class_breakdown"],
        "orig_png_base64": encode_png_data_uri(res["img_rgb"]),
        "mask_png_base64": encode_png_data_uri(res["mask_rgb"]),
        "overlay_png_base64": encode_png_data_uri(res["overlay_rgb"]),
        "saved_upload": saved_upload,
    }


@app.post("/api/segment/all")
async def api_segment_all(
    file: Optional[UploadFile] = File(None),
    preset_id: Optional[str] = Form(None),
    upload_id: Optional[str] = Form(None),
    alpha: float = Form(0.45),
) -> Dict[str, Any]:
    """Run ALL available trained models on the same photo and return every model's segmentation."""
    img_rgb, saved_upload = await _resolve_input_rgb(file, preset_id, upload_id)
    avail = discover_available_models()
    outputs = []
    for mk in avail.keys():
        r = run_single_model_on_rgb(img_rgb, model_key=mk, alpha=alpha)
        outputs.append(
            {
                "model_key": r["model_key"],
                "model_display_name": r["model_display_name"],
                "model_short_name": r["model_short_name"],
                "kind": r["kind"],
                "device": r["device"],
                "inference_ms": r["inference_ms"],
                "class_breakdown": r["class_breakdown"],
                "mask_png_base64": encode_png_data_uri(r["mask_rgb"]),
                "overlay_png_base64": encode_png_data_uri(r["overlay_rgb"]),
            }
        )
    return {
        "width": int(img_rgb.shape[1]),
        "height": int(img_rgb.shape[0]),
        "orig_png_base64": encode_png_data_uri(img_rgb),
        "saved_upload": saved_upload,
        "results": outputs,
    }


@app.post("/api/compare")
async def api_compare(
    file: Optional[UploadFile] = File(None),
    preset_id: Optional[str] = Form(None),
    upload_id: Optional[str] = Form(None),
    model_a: str = Form("dl_resnet34_unet"),
    model_b: str = Form("dl_resnet34_universal"),
    alpha: float = Form(0.45),
) -> Dict[str, Any]:
    """Run two models on the exact same image for side-by-side comparison."""
    img_rgb, saved_upload = await _resolve_input_rgb(file, preset_id, upload_id)
    res_a = run_single_model_on_rgb(img_rgb, model_key=model_a, alpha=alpha)
    res_b = run_single_model_on_rgb(img_rgb, model_key=model_b, alpha=alpha)

    def _pack(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "model_key": r["model_key"],
            "model_display_name": r["model_display_name"],
            "model_short_name": r["model_short_name"],
            "kind": r["kind"],
            "device": r["device"],
            "inference_ms": r["inference_ms"],
            "class_breakdown": r["class_breakdown"],
            "mask_png_base64": encode_png_data_uri(r["mask_rgb"]),
            "overlay_png_base64": encode_png_data_uri(r["overlay_rgb"]),
        }

    return {
        "width": int(img_rgb.shape[1]),
        "height": int(img_rgb.shape[0]),
        "orig_png_base64": encode_png_data_uri(img_rgb),
        "saved_upload": saved_upload,
        "model_a": _pack(res_a),
        "model_b": _pack(res_b),
    }


@app.post("/segment/image", responses={200: {"content": {"image/png": {}}}})
async def segment_image_direct(
    file: UploadFile = File(..., description="Satellite or aerial RGB image"),
    model_key: str = Query("auto"),
    mode: Literal["overlay", "mask", "side_by_side"] = Query("overlay"),
    alpha: float = Query(0.45, ge=0.0, le=1.0),
) -> Response:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    img_rgb = decode_uploaded_image(raw)
    res = run_single_model_on_rgb(img_rgb, model_key=model_key, alpha=alpha)
    key_map = {
        "overlay": res["overlay_rgb"],
        "mask": res["mask_rgb"],
        "side_by_side": res["side_by_side_rgb"],
    }
    png_bytes = encode_png_bytes(key_map[mode])
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"X-Model-Used": res["model_key"], "X-Inference-Ms": str(res["inference_ms"])},
    )


@app.get("/api/results")
def get_results_dashboard() -> Dict[str, Any]:
    """Serve results.csv, ablation summary, and dataset metadata for the React dashboard."""
    csv_path = PROJECT_ROOT / CFG["outputs"]["results_csv"]
    rows: List[Dict[str, Any]] = []
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df.replace({np.nan: None})
        rows = df.to_dict(orient="records")

    ablation_summary = None
    abl_path = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "ablation_summary.json"
    if abl_path.exists():
        with open(abl_path, "r", encoding="utf-8") as f:
            ablation_summary = json.load(f)

    dataset_summary = {}
    info_path = PROJECT_ROOT / CFG["data"]["data_info_file"]
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        dataset_summary = {
            "num_parent_tiles": d.get("num_parent_tiles", 8),
            "num_images": d.get("num_images", 72),
            "total_pixels": d.get("total_pixels", 0),
            "unknown_colors": d.get("num_unknown_unique_colors", 0),
        }

    universal_summary = None
    univ_path = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "universal_results.json"
    if univ_path.exists():
        with open(univ_path, "r", encoding="utf-8") as f:
            u = json.load(f)
        universal_summary = {
            "total_train_time_s": u.get("total_train_time_s"),
            "best_epoch": u.get("best_epoch"),
            "dubai_only_dubai_test_mIoU": u.get("dubai_only_baseline", {}).get("dubai_test_mIoU"),
            "dubai_only_lc_zeroshot_mIoU": u.get("dubai_only_baseline", {}).get("landcover_test_zeroshot_mIoU"),
            "universal_dubai_test_mIoU": u.get("universal_dubai_test_metrics", {}).get("mIoU"),
            "universal_dubai_bldg_iou": u.get("universal_dubai_test_metrics", {}).get("iou_Building"),
            "universal_dubai_road_iou": u.get("universal_dubai_test_metrics", {}).get("iou_Road"),
            "universal_lc_test_mIoU": u.get("universal_landcover_test_metrics", {}).get("mIoU"),
            "universal_lc_test_dice": u.get("universal_landcover_test_metrics", {}).get("macro_dice"),
            "universal_lc_pixel_acc": u.get("universal_landcover_test_metrics", {}).get("pixel_accuracy"),
        }

    pro_summary = None
    pro_path = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "pro_results.json"
    if pro_path.exists():
        with open(pro_path, "r", encoding="utf-8") as f:
            p = json.load(f)
        pro_summary = {
            "total_train_time_s": p.get("total_train_time_s"),
            "best_epoch": p.get("best_epoch"),
            "epochs_ran": p.get("epochs_ran"),
            "comparison_3gen": p.get("comparison_3gen"),
        }

    pro_tta_summary = None
    pro_tta_path = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "pro_tta_results.json"
    if pro_tta_path.exists():
        with open(pro_tta_path, "r", encoding="utf-8") as f:
            pro_tta_summary = json.load(f)

    roadplus_summary = None
    rp_path = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "roadplus_results.json"
    if rp_path.exists():
        with open(rp_path, "r", encoding="utf-8") as f:
            roadplus_summary = json.load(f)

    omni_summary = None
    om_path = PROJECT_ROOT / CFG["dl"]["checkpoints_dir"] / "omni_results.json"
    if om_path.exists():
        with open(om_path, "r", encoding="utf-8") as f:
            omni_summary = json.load(f)

    top3_comparison = None
    top3_path = PROJECT_ROOT / "cache" / "top3_comparison.json"
    if top3_path.exists():
        with open(top3_path, "r", encoding="utf-8") as f:
            top3_comparison = json.load(f).get("models")

    stage_metrics = None
    stage_path = FIGURES_DIR / "presentation" / "stage_metrics.json"
    if stage_path.exists():
        with open(stage_path, "r", encoding="utf-8") as f:
            stage_metrics = json.load(f)

    return {
        "rows": rows,
        "ablation_summary": ablation_summary,
        "dataset_summary": dataset_summary,
        "universal_summary": universal_summary,
        "pro_summary": pro_summary,
        "pro_tta_summary": pro_tta_summary,
        "roadplus_summary": roadplus_summary,
        "omni_summary": omni_summary,
        "top3_comparison": top3_comparison,
        "stage_metrics": stage_metrics,
    }


@app.get("/api/figures")
def list_figures() -> Dict[str, Any]:
    """Return categorized list of all clean, up-to-date project figures."""
    catalog = {
        "evolution": [
            ("presentation/stages/step5_full_evolution_heatmap.png", "Полная тепловая карта эволюции v1 → v5 на 6 тестах", "Итоговая матрица качества всех 5 поколений ResNet-34 U-Net на 6 независимых тестовых датасетах."),
            ("presentation/03_baseline_vs_final_metrics.png", "Базовая v1 (Dubai) vs Финальная v5 (Omni)", "Прямое сопоставление базовой нейросети и финальной мульти-доменной модели по всем 6 регионам."),
            ("presentation/04_visual_before_after_realworld.png", "Визуальное сравнение ДО и ПОСЛЕ на реальных снимках", "Как изменились маски сегментации на реальных загруженных снимках (здания, дороги и вода)."),
            ("presentation/stages/step1_v1_to_v2.png", "Шаг 1: v1 Dubai → v2 Universal (+LandCover.ai)", "Скачок на европейских/зелёных ландшафтах (+0.513 mIoU) без забывания Дубая."),
            ("presentation/stages/step2_v2_to_v3.png", "Шаг 2: v2 Universal → v3 Pro (+LoveDA Urban)", "Прорыв по плотной городской застройке: LoveDA Building IoU 0.456 → 0.677."),
            ("presentation/stages/step3_v3_to_v4.png", "Шаг 3: v3 Pro → v4 Road+ (+Massachusetts Roads)", "Рост точности дорожной сети: Massachusetts Road IoU 0.344 → 0.494 (+44%)."),
            ("presentation/stages/step4_v4_to_v5.png", "Шаг 4: v4 Road+ → v5 Omni (+DeepGlobe & Global Water)", "Улучшение сегментации водоёмов, рек и озёр с рябью: WB Water IoU 0.316 → 0.585 (+85%)."),
        ],
        "datasets": [
            ("presentation/datasets/ds_01_dubai.png", "Датасет 1: Dubai MBRSC (базовый, 5 классов)", "72 спутниковых снимка высокого разрешения (8 тайлов), разбиение строго по родительским тайлам."),
            ("presentation/datasets/ds_02_landcover.png", "Датасет 2: LandCover.ai (Европа / Польша)", "Аэроснимки 0.25–0.5 м/пикс для обобщения на зелёные города и загородные ландшафты."),
            ("presentation/datasets/ds_03_loveda.png", "Датасет 3: LoveDA Urban (плотные мегаполисы)", "Высокоплотная многоэтажная застройка, сложные тени и дорожные развязки."),
            ("presentation/datasets/ds_04_massroads.png", "Датасет 4: Massachusetts Roads (дорожная сеть)", "Узкие магистрали, шоссе и второстепенные дороги на аэроснимках."),
            ("presentation/datasets/ds_05_water.png", "Датасет 5–6: DeepGlobe 0.5m Water + Global Water Bodies", "Бирюзовые озёра с волновой рябью, мутные реки, каналы и береговые линии."),
        ],
        "eval": [
            ("presentation/01_baseline_8models_dubai.png", "Бенчмарк 8 базовых моделей (ML → MLP → CNN)", "Сравнение 4 классических ML и 4 нейросетей на Dubai Test по mIoU и скорости."),
            ("presentation/02_baseline_gallery_dubai.png", "Визуальная галерея базовых моделей (Dubai Test)", "Почему табличный LightGBM и Pixel MLP дают шум, а 2D U-Net выделяет чёткие контуры."),
            ("eval/02_per_class_iou_comparison.png", "Поклассовый Test IoU (ML → MLP → U-Net)", "Рост IoU на зданиях (в 3 раза) и дорогах (в 2 раза) у ResNet-34 U-Net."),
            ("eval/03_confusion_matrices_grid.png", "Нормализованные матрицы ошибок (Test)", "Типовые пары путаницы между классами (серые крыши ↔ дороги, тень ↔ вода)."),
            ("eval/05_tp_fp_fn_overlays.png", "Карты ошибок TP / FP / FN (Здания и Дороги)", "Сравнение границ и пропусков объектов между лучшим ML и лучшим DL."),
            ("eval/06_conv1_feature_maps.png", "Карты признаков первого слоя Conv1 (XAI)", "Выученные детекторы граней, крыш и дорожных полос в ResNet-34 U-Net."),
            ("eval/07_se_channel_attention_maps.png", "Канальное внимание SEBlock в SE-UNet (XAI)", "Веса возбуждения каналов и карты топ-3 усиленных vs подавленных признаков."),
        ],
        "eda": [
            ("eda/01_class_balance_per_split.png", "Баланс классов по сплитам и тайлам", "Доли 5 классов в Train/Val/Test и тепловая карта по 8 родительским тайлам."),
            ("eda/02_rgb_hsv_lab_hist_kde.png", "Гистограммы и KDE в RGB / HSV / LAB", "Перекрытие цветов серых крыш и дорог — обоснование перехода от пиксельного ML к 2D CNN."),
            ("eda/03_pca_2d_projection.png", "2D PCA проекция 27 признаков пикселей", "StandardScaler + PCA обучены строго на Train (67.1% объяснённой дисперсии)."),
            ("eda/04_connected_components_areas.png", "Площади связных компонент объектов", "Сравнение размеров компактных зданий и протяжённых дорог (log1p шкала)."),
            ("eda/05_duplicate_and_quality_check.png", "Проверка дубликатов и утечек (dHash)", "0 точных и 0 перцептивных дубликатов; мин. межсплитовое расстояние 19 бит."),
            ("eda/06_mask_overlays.png", "Примеры исходных снимков и масок", "Визуальная верификация разметки по сплитам Train, Val и Test."),
        ],
        "ablation": [
            ("ablations/resnet34_unet_ablations.png", "Пофакторные абляции ResNet-34 U-Net (20 эпох)", "Сравнение Loss, Optimizer, Learning Rate и LR Schedule строго по Val mIoU."),
            ("ml/optuna_lightgbm_study.png", "Оптимизация LightGBM через Optuna (30 триалов)", "История поиска TPE и важности гиперпараметров на валидации."),
            ("ml/ml_feature_importances.png", "Важности 27 признаков (RF и LightGBM)", "Вклад каналов RGB/HSV/LAB, ExG, локальных окон 3×3/7×7, Sobel и Laplacian."),
        ],
    }

    out: Dict[str, List[Dict[str, str]]] = {}
    for group, items in catalog.items():
        group_list = []
        for rel_path, title, desc in items:
            if (FIGURES_DIR / rel_path).exists():
                group_list.append(
                    {
                        "url": f"/static/figures/{rel_path}",
                        "title": title,
                        "description": desc,
                    }
                )
        out[group] = group_list

    # Learning curves: fine-tuned generations + baseline DL architectures
    curves_list: List[Dict[str, str]] = []
    ft_curves = [
        ("omni/omni_training_curves.png", "v5: ResNet-34 Omni (5 доменов + вода)", "Динамика Val mIoU и Water IoU на 5 доменах без забывания."),
        ("roadplus/roadplus_training_curves.png", "v4: ResNet-34 Road+ (4 домена + дороги)", "Рост Road IoU на валидации при стабильном общем 5-классовом mIoU."),
        ("pro/pro_training_curves.png", "v3: ResNet-34 Pro (Dubai + LandCover + LoveDA)", "Три-доменная сходимость Val mIoU и Building IoU."),
        ("universal/universal_training_curves.png", "v2: ResNet-34 Universal (Dubai + LandCover.ai)", "Кросс-доменное дообучение с 2× повтором Дубая (Anti-Forgetting)."),
    ]
    for rel_path, title, desc in ft_curves:
        if (FIGURES_DIR / rel_path).exists():
            curves_list.append(
                {
                    "url": f"/static/figures/{rel_path}",
                    "title": title,
                    "description": desc,
                }
            )

    curves_dir = FIGURES_DIR / "dl_curves"
    if curves_dir.exists():
        for p in sorted(curves_dir.glob("dl_*_curve.png")):
            curves_list.append(
                {
                    "url": f"/static/figures/dl_curves/{p.name}",
                    "title": p.stem.replace("_curve", ""),
                    "description": "Кривая Train/Val Loss и Validation mIoU / Dice по эпохам (базовый Dubai).",
                }
            )
    out["curves"] = curves_list
    return out


@app.get("/", response_class=HTMLResponse)
def serve_root() -> Response:
    index_html = FRONTEND_DIST / "index.html"
    if index_html.exists():
        return FileResponse(index_html)
    return HTMLResponse(
        "<h2>Frontend not built yet.</h2><p>Run <code>npm run build</code> inside <code>frontend/</code> or open <a href='/docs'>/docs</a>.</p>"
    )


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
