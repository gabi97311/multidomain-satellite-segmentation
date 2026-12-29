"""Deep Learning architectures: PixelMLP (64-32-5), Custom U-Net, SE-UNet, and ResNet-34 U-Net."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("HF_HUB_CACHE", str(_ROOT / "cache" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if (_ROOT / "cache" / "hf_cache" / "models--smp-hub--resnet34.imagenet").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class PixelMLP(nn.Module):
    """
    Non-spatial pixel-wise MLP (3 -> 64 -> 32 -> 5) using strictly Linear + BatchNorm1d + ReLU + Dropout
    with Kaiming initialization (zero convolutions; 1x1 pixel receptive field).
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 32, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(-1, c)
        out = self.net(flat)
        return out.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()


class ConvBlock(nn.Module):
    """Standard 2x(Conv2d -> BatchNorm2d -> Activation) block with optional Dropout2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        leaky: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        act_cls = (lambda: nn.LeakyReLU(0.1, inplace=True)) if leaky else (lambda: nn.ReLU(inplace=True))
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            act_cls(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            act_cls(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention: AdaptiveAvgPool2d(1) -> Linear -> ReLU -> Linear -> Sigmoid."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )
        self.record_attention: bool = False
        self.last_weights: Optional[torch.Tensor] = None
        self.last_features: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = self.pool(x).view(b, c)
        w = self.fc(s)  # (B, C)
        out = x * w.view(b, c, 1, 1)
        if self.record_attention:
            self.last_weights = w.detach().cpu()
            self.last_features = out.detach().cpu()
        return out


class CustomUNet(nn.Module):
    """4-stage U-Net trained from scratch (optionally upgraded with SEBlock + LeakyReLU for SE-UNet)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_ch: int = 32,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        self.use_se = use_se
        leaky = use_se

        c1, c2, c3, c4, cb = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        self.enc1 = ConvBlock(in_channels, c1, leaky=leaky, dropout=0.0)
        self.se1 = SEBlock(c1) if use_se else nn.Identity()

        self.enc2 = ConvBlock(c1, c2, leaky=leaky, dropout=0.05)
        self.se2 = SEBlock(c2) if use_se else nn.Identity()

        self.enc3 = ConvBlock(c2, c3, leaky=leaky, dropout=0.10)
        self.se3 = SEBlock(c3) if use_se else nn.Identity()

        self.enc4 = ConvBlock(c3, c4, leaky=leaky, dropout=0.15)
        self.se4 = SEBlock(c4) if use_se else nn.Identity()

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(c4, cb, leaky=leaky, dropout=0.20)
        self.se_bot = SEBlock(cb) if use_se else nn.Identity()

        self.up4 = nn.ConvTranspose2d(cb, c4, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(c4 * 2, c4, leaky=leaky, dropout=0.10)
        self.se_d4 = SEBlock(c4) if use_se else nn.Identity()

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 * 2, c3, leaky=leaky, dropout=0.05)
        self.se_d3 = SEBlock(c3) if use_se else nn.Identity()

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 * 2, c2, leaky=leaky, dropout=0.0)
        self.se_d2 = SEBlock(c2) if use_se else nn.Identity()

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 * 2, c1, leaky=leaky, dropout=0.0)
        self.se_d1 = SEBlock(c1) if use_se else nn.Identity()

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)
        self._init_weights(leaky=leaky)

    def _init_weights(self, leaky: bool) -> None:
        nonlin = "leaky_relu" if leaky else "relu"
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity=nonlin)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.se1(self.enc1(x))
        e2 = self.se2(self.enc2(self.pool(e1)))
        e3 = self.se3(self.enc3(self.pool(e2)))
        e4 = self.se4(self.enc4(self.pool(e3)))

        b = self.se_bot(self.bottleneck(self.pool(e4)))

        d4 = self.se_d4(self.dec4(torch.cat([self.up4(b), e4], dim=1)))
        d3 = self.se_d3(self.dec3(torch.cat([self.up3(d4), e3], dim=1)))
        d2 = self.se_d2(self.dec2(torch.cat([self.up2(d3), e2], dim=1)))
        d1 = self.se_d1(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))
        return self.head(d1)


def build_model(arch: str, num_classes: int = 5) -> nn.Module:
    """Factory returning one of the 4 required DL models."""
    key = arch.lower()
    if key == "pixel_mlp":
        return PixelMLP(in_channels=3, num_classes=num_classes)
    if key == "custom_unet":
        return CustomUNet(in_channels=3, num_classes=num_classes, base_ch=32, use_se=False)
    if key == "se_unet":
        return CustomUNet(in_channels=3, num_classes=num_classes, base_ch=32, use_se=True)
    if key == "resnet34_unet":
        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )
    raise ValueError(f"Unknown architecture: {arch}")


def uses_imagenet_normalization(arch: str) -> bool:
    return arch.lower() == "resnet34_unet"


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
