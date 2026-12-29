"""PyTorch Dataset and DataLoader wrappers over cached 512x512 patches with train-only augmentations."""
from __future__ import annotations

import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from pathlib import Path
from typing import Any, Dict, List, Tuple

import albumentations as A
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.core.utils import PROJECT_ROOT


def build_train_augmentations() -> A.Compose:
    """Lossless D4 aerial symmetries + photometric jitter applied STRICTLY to Train patches."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=12, p=0.35),
        ]
    )


class CachedPatchDataset(Dataset):
    """Fast disk-cached 512x512 patch dataset loading raw uint8 .npy arrays."""

    def __init__(
        self,
        patch_records: List[Dict[str, Any]],
        mean: List[float],
        std: List[float],
        augment: bool = False,
    ) -> None:
        self.records = patch_records
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.transform = build_train_augmentations() if augment else None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img = np.load(PROJECT_ROOT / rec["img_npy"])   # (512, 512, 3) uint8
        mask = np.load(PROJECT_ROOT / rec["msk_npy"])  # (512, 512) uint8

        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        img_f = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        img_t = torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64)))
        return img_t, mask_t


def build_dataloaders(
    split_data: Dict[str, Any],
    stats_data: Dict[str, Any],
    use_imagenet_stats: bool,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    smoke: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and val DataLoaders (must be called under `if __name__ == '__main__':` on Windows)."""
    mean = stats_data["imagenet_rgb_mean"] if use_imagenet_stats else stats_data["train_rgb_mean"]
    std = stats_data["imagenet_rgb_std"] if use_imagenet_stats else stats_data["train_rgb_std"]

    train_recs = split_data["cached_patches"]["train"]
    val_recs = split_data["cached_patches"]["val"]
    if smoke:
        train_recs = train_recs[: max(batch_size * 2, 8)]
        val_recs = val_recs[: max(batch_size * 2, 8)]

    train_ds = CachedPatchDataset(train_recs, mean=mean, std=std, augment=True)
    val_ds = CachedPatchDataset(val_recs, mean=mean, std=std, augment=False)

    use_persistent = bool(persistent_workers and num_workers > 0)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
        drop_last=True,  # Stabilizes BatchNorm on small GPU batches
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent,
        drop_last=False,
    )
    return train_loader, val_loader
