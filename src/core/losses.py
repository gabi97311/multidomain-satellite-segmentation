"""Segmentation loss functions (CE, Weighted CE, Soft Dice, Combined CE+Dice) supporting ignore_index."""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice loss evaluated in FP32 with strict exclusion of ignore_index pixels."""

    def __init__(self, num_classes: int = 5, ignore_index: int = 255, smooth: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        probs = F.softmax(logits_f, dim=1)  # (B, C, H, W)

        valid = targets != self.ignore_index  # (B, H, W)
        if not torch.any(valid):
            return logits_f.sum() * 0.0

        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_mask = valid.unsqueeze(1).float()
        probs = probs * valid_mask
        one_hot = one_hot * valid_mask

        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


class CombinedCEDiceLoss(nn.Module):
    """0.5 * CrossEntropy + 0.5 * SoftDice loss ignoring Unlabeled pixels."""

    def __init__(
        self,
        num_classes: int = 5,
        ignore_index: int = 255,
        ce_weight: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = SoftDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, targets) + (1.0 - self.ce_weight) * self.dice(logits, targets)


def build_loss(
    loss_name: str,
    num_classes: int = 5,
    ignore_index: int = 255,
    class_weights_list: Optional[List[float]] = None,
    device: str = "cuda",
) -> nn.Module:
    """Factory for 'ce', 'weighted_ce', 'dice', and 'ce_dice'."""
    name = loss_name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    if name == "weighted_ce":
        if class_weights_list is None:
            raise ValueError("weighted_ce requires train-only class_weights_list")
        w = torch.tensor(class_weights_list, dtype=torch.float32, device=device)
        return nn.CrossEntropyLoss(weight=w, ignore_index=ignore_index)
    if name == "dice":
        return SoftDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
    if name == "ce_dice":
        return CombinedCEDiceLoss(num_classes=num_classes, ignore_index=ignore_index, ce_weight=0.5)
    raise ValueError(f"Unknown loss_name: {loss_name}")
