"""Fast vectorized per-pixel feature extraction (RGB, HSV, LAB, ExG, 3x3 & 7x7 mean/std, Sobel, Laplacian)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np


FEATURE_NAMES: List[str] = [
    # Raw RGB [0, 1]
    "R", "G", "B",
    # HSV [0, 1]
    "H", "S", "V",
    # CIE-LAB [0, 1]
    "L", "A_lab", "B_lab",
    # Visible vegetation index
    "ExG",
    # 3x3 neighborhood mean & std per RGB channel
    "mean3_R", "mean3_G", "mean3_B",
    "std3_R", "std3_G", "std3_B",
    # 7x7 neighborhood mean & std per RGB channel
    "mean7_R", "mean7_G", "mean7_B",
    "std7_R", "std7_G", "std7_B",
    # Edge & texture descriptors on luminance
    "sobel_dx", "sobel_dy", "sobel_mag",
    "laplacian", "laplacian_abs",
]


def _local_mean_std(img_f: np.ndarray, ksize: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local box-filter mean and std using reflect padding."""
    mean = cv2.blur(img_f, (ksize, ksize), borderType=cv2.BORDER_REFLECT_101)
    mean_sq = cv2.blur(img_f * img_f, (ksize, ksize), borderType=cv2.BORDER_REFLECT_101)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, np.sqrt(var)


def extract_pixel_features(img_rgb: np.ndarray) -> np.ndarray:
    """
    Given an (H, W, 3) uint8 RGB image, return an (H, W, 27) float32 feature tensor
    aligned with FEATURE_NAMES.
    """
    img_f = img_rgb.astype(np.float32) / 255.0

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] /= 179.0
    hsv[:, :, 1] /= 255.0
    hsv[:, :, 2] /= 255.0

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0

    # Excess Green index: ExG = 2*G - R - B
    exg = (2.0 * img_f[:, :, 1] - img_f[:, :, 0] - img_f[:, :, 2])[..., None]

    mean3, std3 = _local_mean_std(img_f, 3)
    mean7, std7 = _local_mean_std(img_f, 7)

    gray = cv2.cvtColor(img_f, cv2.COLOR_RGB2GRAY)
    sobel_dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    sobel_dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    sobel_mag = np.hypot(sobel_dx, sobel_dy)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    lap_abs = np.abs(lap)

    edge_feats = np.stack([sobel_dx, sobel_dy, sobel_mag, lap, lap_abs], axis=-1)

    feats = np.concatenate([img_f, hsv, lab, exg, mean3, std3, mean7, std7, edge_feats], axis=-1)
    return feats.astype(np.float32, copy=False)


def sample_stratified_pixels(
    samples: List[Dict],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    num_classes: int,
    ignore_index: int,
    total_pixels: int,
    seed: int = 42,
    balanced: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample ~total_pixels stratified across the 5 target classes from a list of tile image records.
    If balanced=True, draws equal quotas per class (ideal for EDA KDE/PCA).
    If balanced=False, preserves exact split class proportions across images (ideal for ML training/validation).
    """
    from src.core.utils import encode_rgb_mask

    rng = np.random.default_rng(seed)

    # First pass: count how many pixels of each class exist in each image
    n_imgs = len(samples)
    counts_matrix = np.zeros((n_imgs, num_classes), dtype=np.int64)
    encoded_masks: List[np.ndarray] = []

    for i, rec in enumerate(samples):
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        m_idx = encode_rgb_mask(mask_rgb, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)
        encoded_masks.append(m_idx)
        valid = m_idx[m_idx != ignore_index]
        if valid.size > 0:
            counts_matrix[i] = np.bincount(valid, minlength=num_classes)

    class_totals = counts_matrix.sum(axis=0)
    grand_total = max(int(class_totals.sum()), 1)
    if balanced:
        class_quotas = [total_pixels // num_classes for _ in range(num_classes)]
    else:
        class_quotas = [max(1, int(round(total_pixels * (int(class_totals[c]) / grand_total)))) for c in range(num_classes)]

    X_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []

    for i, rec in enumerate(samples):
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        feats_hw = extract_pixel_features(img_rgb)
        m_idx = encoded_masks[i]

        flat_feats = feats_hw.reshape(-1, feats_hw.shape[-1])
        flat_mask = m_idx.reshape(-1)

        for c in range(num_classes):
            avail = counts_matrix[i, c]
            if avail == 0 or class_totals[c] == 0:
                continue
            # Proportional allocation of class_quotas[c] across images containing class c
            take = int(round(class_quotas[c] * (avail / class_totals[c])))
            if take <= 0 and avail > 0 and class_quotas[c] >= n_imgs:
                take = 1
            take = min(take, int(avail))
            if take <= 0:
                continue
            cls_indices = np.flatnonzero(flat_mask == c)
            chosen = rng.choice(cls_indices, size=take, replace=False)
            X_chunks.append(flat_feats[chosen])
            y_chunks.append(np.full(take, c, dtype=np.int64))

    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)

    # Trim or top-up slightly so count is close to total_pixels and shuffled deterministically
    perm = rng.permutation(len(y))
    if len(perm) > total_pixels:
        perm = perm[:total_pixels]
    return X[perm], y[perm]
