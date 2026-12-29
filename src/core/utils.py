"""Shared configuration, seeding, color mapping, and metric utilities."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "cache" / "torch_home"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / "cache" / "hf_cache"))
if (PROJECT_ROOT / "cache" / "hf_cache" / "models--smp-hub--resnet34.imagenet").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load shared YAML configuration."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch while keeping cuDNN fast."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def get_class_definitions(cfg: Dict[str, Any]) -> Tuple[List[str], Dict[Tuple[int, int, int], int], Dict[int, Tuple[int, int, int]]]:
    """Return class names (0..4), RGB->index lookup (including Unlabeled=255), and index->RGB lookup."""
    classes_cfg = cfg["data"]["classes"]
    class_names: List[str] = []
    rgb_to_idx: Dict[Tuple[int, int, int], int] = {}
    idx_to_rgb: Dict[int, Tuple[int, int, int]] = {}

    for idx in sorted(int(k) for k in classes_cfg.keys()):
        entry = classes_cfg[idx] if idx in classes_cfg else classes_cfg[str(idx)]
        rgb = tuple(int(c) for c in entry["rgb"])
        class_names.append(entry["name"])
        rgb_to_idx[rgb] = idx
        idx_to_rgb[idx] = rgb

    unlabeled = cfg["data"]["unlabeled"]
    unlab_rgb = tuple(int(c) for c in unlabeled["rgb"])
    unlab_idx = int(unlabeled["index"])
    rgb_to_idx[unlab_rgb] = unlab_idx
    idx_to_rgb[unlab_idx] = unlab_rgb
    return class_names, rgb_to_idx, idx_to_rgb


def encode_rgb_mask(
    mask_rgb: np.ndarray,
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    ignore_index: int = 255,
    nearest_fallback: bool = False,
) -> np.ndarray:
    """Convert an (H, W, 3) uint8 RGB mask to (H, W) uint8 class IDs."""
    h, w, _ = mask_rgb.shape
    out = np.full((h, w), ignore_index, dtype=np.uint8)

    # Pack RGB into a single 24-bit integer for fast exact vectorized lookup
    packed = (
        (mask_rgb[:, :, 0].astype(np.int32) << 16)
        | (mask_rgb[:, :, 1].astype(np.int32) << 8)
        | mask_rgb[:, :, 2].astype(np.int32)
    )
    matched = np.zeros((h, w), dtype=bool)
    for (r, g, b), idx in rgb_to_idx.items():
        code = (r << 16) | (g << 8) | b
        m = packed == code
        out[m] = idx
        matched |= m

    if nearest_fallback and not np.all(matched):
        # Map any residual compressed/anti-aliased boundary pixels to nearest known palette color
        palette_rgbs = np.array(list(rgb_to_idx.keys()), dtype=np.float32)  # (K, 3)
        palette_idxs = np.array(list(rgb_to_idx.values()), dtype=np.uint8)  # (K,)
        unk_pixels = mask_rgb[~matched].astype(np.float32)  # (U, 3)
        dists = np.sum((unk_pixels[:, None, :] - palette_rgbs[None, :, :]) ** 2, axis=-1)
        nearest = palette_idxs[np.argmin(dists, axis=1)]
        out[~matched] = nearest

    return out


def decode_mask_to_rgb(mask_idx: np.ndarray, idx_to_rgb: Dict[int, Tuple[int, int, int]]) -> np.ndarray:
    """Convert an (H, W) integer mask back into an (H, W, 3) uint8 RGB image for visualization."""
    h, w = mask_idx.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, color in idx_to_rgb.items():
        rgb[mask_idx == idx] = color
    return rgb


def update_confusion_matrix(
    cm: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 5,
    ignore_index: int = 255,
) -> np.ndarray:
    """Accumulate confusion matrix counts (rows=true, cols=pred), ignoring ignore_index."""
    valid = (targets != ignore_index) & (targets >= 0) & (targets < num_classes)
    if not np.any(valid):
        return cm
    t = targets[valid].astype(np.int64)
    p = preds[valid].astype(np.int64)
    bincount = np.bincount(num_classes * t + p, minlength=num_classes * num_classes)
    cm += bincount.reshape(num_classes, num_classes)
    return cm


def metrics_from_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    """Compute per-class IoU, Dice, Precision, Recall, macro averages, and pixel accuracy from CM."""
    cm_f = cm.astype(np.float64)
    tp = np.diag(cm_f)
    fp = cm_f.sum(axis=0) - tp
    fn = cm_f.sum(axis=1) - tp
    support = cm_f.sum(axis=1)

    eps = 1e-12
    iou = np.where((tp + fp + fn) > 0, tp / (tp + fp + fn + eps), np.nan)
    dice = np.where((2 * tp + fp + fn) > 0, (2 * tp) / (2 * tp + fp + fn + eps), np.nan)
    precision = np.where((tp + fp) > 0, tp / (tp + fp + eps), 0.0)
    recall = np.where((tp + fn) > 0, tp / (tp + fn + eps), 0.0)

    total_pixels = cm_f.sum()
    pixel_acc = float(tp.sum() / (total_pixels + eps)) if total_pixels > 0 else 0.0

    result: Dict[str, Any] = {
        "mIoU": float(np.nanmean(iou)),
        "macro_dice": float(np.nanmean(dice)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "pixel_accuracy": pixel_acc,
        "per_class": {},
    }
    for i, name in enumerate(class_names):
        result["per_class"][name] = {
            "iou": float(iou[i]) if not np.isnan(iou[i]) else 0.0,
            "dice": float(dice[i]) if not np.isnan(dice[i]) else 0.0,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "support": int(support[i]),
        }
        result[f"iou_{name}"] = float(iou[i]) if not np.isnan(iou[i]) else 0.0
        result[f"dice_{name}"] = float(dice[i]) if not np.isnan(dice[i]) else 0.0

    return result


def config_hash(spec: Dict[str, Any]) -> str:
    """Deterministic SHA-256 short hash for deduplicating identical training runs."""
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
