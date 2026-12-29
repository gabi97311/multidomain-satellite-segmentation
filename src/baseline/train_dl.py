"""Step 5 (Pipeline 3): Deep Learning trainer for PixelMLP, Custom U-Net, SE-UNet, and ResNet-34 U-Net."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import build_dataloaders
from src.core.losses import build_loss
from src.core.models import build_model, count_trainable_parameters, uses_imagenet_normalization
from src.core.utils import (
    PROJECT_ROOT,
    config_hash,
    encode_rgb_mask,
    ensure_dir,
    get_class_definitions,
    load_config,
    metrics_from_confusion_matrix,
    set_seed,
    update_confusion_matrix,
)


ARCH_DISPLAY_NAMES = {
    "pixel_mlp": "Pixel MLP (64-32-5)",
    "custom_unet": "Custom U-Net",
    "se_unet": "SE-UNet",
    "resnet34_unet": "U-Net (ResNet-34)",
}


def build_optimizer(model: nn.Module, opt_name: str, lr: float) -> torch.optim.Optimizer:
    name = opt_name.lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-2)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    raise ValueError(f"Unknown optimizer: {opt_name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_name: str,
    max_epochs: int,
    base_lr: float,
) -> Any:
    name = sched_name.lower()
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _ep: 1.0)
    if name == "linear":
        return torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.1, total_iters=max(max_epochs, 1)
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(max_epochs, 1), eta_min=base_lr * 0.01
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
        )
    raise ValueError(f"Unknown scheduler: {sched_name}")


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    class_names: List[str],
    use_amp: bool = True,
) -> Tuple[float, Dict[str, Any], np.ndarray]:
    """Evaluate validation DataLoader without gradients."""
    model.eval()
    val_loss_sum = 0.0
    n_batches = 0
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    for imgs, masks in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=torch.float16):
            logits = model(imgs)
            loss = criterion(logits, masks)
        val_loss_sum += float(loss.item())
        n_batches += 1
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        cm = update_confusion_matrix(cm, preds, masks.cpu().numpy(), num_classes=num_classes, ignore_index=ignore_index)

    metrics = metrics_from_confusion_matrix(cm, class_names)
    return val_loss_sum / max(n_batches, 1), metrics, cm


@torch.no_grad()
def predict_full_tile_dl(
    model: nn.Module,
    img_rgb: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    patch_size: int,
    device: torch.device,
    use_amp: bool = True,
    batch_size: int = 8,
) -> np.ndarray:
    """Pad full tile to multiple of patch_size with reflect border, run batched GPU inference, and crop back."""
    model.eval()
    h, w, _ = img_rgb.shape
    ceil_h = math.ceil(h / patch_size) * patch_size
    ceil_w = math.ceil(w / patch_size) * patch_size
    pad_h = ceil_h - h
    pad_w = ceil_w - w

    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = img_rgb

    norm_img = (padded.astype(np.float32) / 255.0 - mean) / std
    coords: List[Tuple[int, int]] = []
    patches: List[np.ndarray] = []
    for y0 in range(0, ceil_h, patch_size):
        for x0 in range(0, ceil_w, patch_size):
            coords.append((y0, x0))
            patches.append(norm_img[y0 : y0 + patch_size, x0 : x0 + patch_size].transpose(2, 0, 1))

    full_pred = np.zeros((ceil_h, ceil_w), dtype=np.uint8)
    for start in range(0, len(patches), batch_size):
        batch_np = np.stack(patches[start : start + batch_size], axis=0)
        batch_t = torch.from_numpy(np.ascontiguousarray(batch_np)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=torch.float16):
            logits = model(batch_t)
        preds = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
        for offset, (y0, x0) in enumerate(coords[start : start + batch_size]):
            full_pred[y0 : y0 + patch_size, x0 : x0 + patch_size] = preds[offset]

    return full_pred[:h, :w]


@torch.no_grad()
def evaluate_test_tiles_dl(
    model: nn.Module,
    test_samples: List[Dict[str, Any]],
    stats_data: Dict[str, Any],
    use_imagenet: bool,
    patch_size: int,
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    class_names: List[str],
    num_classes: int,
    ignore_index: int,
    device: torch.device,
    use_amp: bool = True,
    save_preds_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], np.ndarray, float]:
    """Run full-tile inference on untouched Test split and measure GPU latency (ms/tile)."""
    mean = np.array(
        stats_data["imagenet_rgb_mean"] if use_imagenet else stats_data["train_rgb_mean"],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    std = np.array(
        stats_data["imagenet_rgb_std"] if use_imagenet else stats_data["train_rgb_std"],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    if save_preds_dir is not None:
        ensure_dir(save_preds_dir)

    # GPU warmup on actual first test tile patch grid so one-time cuDNN autotune doesn't distort latency
    if device.type == "cuda" and test_samples:
        w_bgr = cv2.imread(test_samples[0]["image_path"], cv2.IMREAD_COLOR)
        w_rgb = cv2.cvtColor(w_bgr, cv2.COLOR_BGR2RGB)
        _ = predict_full_tile_dl(model, w_rgb, mean, std, patch_size=patch_size, device=device, use_amp=use_amp)
        torch.cuda.synchronize()

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    latencies: List[float] = []

    for rec in test_samples:
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        target = encode_rgb_mask(mask_rgb, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_mask = predict_full_tile_dl(
            model, img_rgb, mean, std, patch_size=patch_size, device=device, use_amp=use_amp
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        cm = update_confusion_matrix(cm, pred_mask, target, num_classes=num_classes, ignore_index=ignore_index)
        if save_preds_dir is not None:
            np.save(save_preds_dir / f"{rec['sample_id']}_pred.npy", pred_mask)

    metrics = metrics_from_confusion_matrix(cm, class_names)
    return metrics, cm, float(np.mean(latencies)) if latencies else 0.0


def load_registry(reg_path: Path) -> Dict[str, Any]:
    if reg_path.exists():
        with open(reg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"runs_by_hash": {}, "aliases": {}}


def save_registry(reg_path: Path, reg: Dict[str, Any]) -> None:
    ensure_dir(reg_path.parent)
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)


def plot_learning_curve(history: List[Dict[str, Any]], title: str, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    eps = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    va_miou = [h["val_mIoU"] for h in history]
    va_dice = [h["val_macro_dice"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(eps, tr_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(eps, va_loss, label="Val Loss", marker="o", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(eps, va_miou, label="Val mIoU", color="#2B6CB0", marker="o", markersize=3)
    axes[1].plot(eps, va_dice, label="Val Macro Dice", color="#38A169", marker="s", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title(f"{title} — Validation Overlap")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_single_dl_experiment(
    cfg: Dict[str, Any],
    split_data: Dict[str, Any],
    stats_data: Dict[str, Any],
    arch: str,
    run_tag: str,
    loss_name: str,
    opt_name: str,
    lr: float,
    sched_name: str,
    max_epochs: int,
    patience: int,
    stage_tag: str = "dl_main",
    smoke: bool = False,
    benchmark_only: bool = False,
    force: bool = False,
    shared_loaders: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    """
    Train one DL configuration with AMP, early stopping, best val mIoU checkpointing,
    and SHA-256 config deduplication so an identical config is never trained twice.
    """
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])
    patch_size = int(cfg["data"]["patch_size"])
    class_names, rgb_to_idx, _ = get_class_definitions(cfg)

    batch_size = int(cfg["dl"]["mlp_batch_size"] if arch == "pixel_mlp" else cfg["dl"]["batch_size"])
    num_workers = 0 if smoke else int(cfg["dl"]["num_workers"])
    use_amp = bool(cfg["dl"]["amp"])

    spec = {
        "arch": arch,
        "loss": loss_name.lower(),
        "optimizer": opt_name.lower(),
        "lr": round(float(lr), 8),
        "scheduler": sched_name.lower(),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "batch_size": batch_size,
        "patch_size": patch_size,
        "seed": seed,
        "smoke": bool(smoke),
    }
    r_hash = config_hash(spec)

    reg_path = PROJECT_ROOT / (
        "checkpoints/smoke_dl/run_registry.json" if smoke else cfg["dl"]["registry_file"]
    )
    if not benchmark_only and not force:
        reg = load_registry(reg_path)
        if r_hash in reg["runs_by_hash"]:
            existing = reg["runs_by_hash"][r_hash]
            ckpt_file = PROJECT_ROOT / existing["checkpoint_path"]
            if ckpt_file.exists():
                print(
                    f"[DEDUP SKIP] Config hash={r_hash} ({spec['arch']}, loss={spec['loss']}, "
                    f"opt={spec['optimizer']}, lr={spec['lr']}, sched={spec['scheduler']}, ep={max_epochs}) "
                    f"already trained as '{existing['primary_tag']}' (best Val mIoU={existing['best_val_mIoU']:.4f}).",
                    flush=True,
                )
                reg["aliases"][run_tag] = r_hash
                save_registry(reg_path, reg)
                return existing

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_imagenet = uses_imagenet_normalization(arch)

    if shared_loaders is not None:
        train_loader, val_loader = shared_loaders
    else:
        train_loader, val_loader = build_dataloaders(
            split_data=split_data,
            stats_data=stats_data,
            use_imagenet_stats=use_imagenet,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=bool(cfg["dl"]["pin_memory"]),
            persistent_workers=bool(cfg["dl"]["persistent_workers"]),
            smoke=smoke,
        )

    model = build_model(arch, num_classes=num_classes).to(device)
    params_count = count_trainable_parameters(model)
    criterion = build_loss(
        loss_name=loss_name,
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_weights_list=stats_data["class_weights_list"],
        device=str(device),
    )
    optimizer = build_optimizer(model, opt_name=opt_name, lr=lr)
    scheduler = build_scheduler(optimizer, sched_name=sched_name, max_epochs=max_epochs, base_lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    ckpt_dir = ensure_dir(
        PROJECT_ROOT / ("checkpoints/smoke_dl" if smoke else cfg["dl"]["checkpoints_dir"])
    )
    ckpt_path = ckpt_dir / f"{run_tag}_{r_hash}_best.pt"

    print(
        f"\n=== TRAINING [{run_tag}] {ARCH_DISPLAY_NAMES.get(arch, arch)} | "
        f"loss={loss_name}, opt={opt_name}, lr={lr}, sched={sched_name}, "
        f"bs={batch_size}, epochs={max_epochs}, params={params_count:,} ===",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val_miou = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, Any] = {}
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    epoch_times: List[float] = []

    mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["project"]["mlflow_experiment"])

    mlflow_ctx = (
        mlflow.start_run(run_name=f"{run_tag}" + ("_SMOKE" if smoke else ""))
        if not benchmark_only
        else None
    )
    if mlflow_ctx is not None:
        mlflow_ctx.__enter__()
        mlflow.set_tags(
            {
                "stage": stage_tag,
                "model_type": ARCH_DISPLAY_NAMES.get(arch, arch),
                "arch": arch,
                "data_version": cfg["project"]["data_version"],
                "config_hash": r_hash,
                "smoke": str(smoke),
            }
        )
        mlflow.log_params({**spec, "params_count": params_count})

    try:
        warmup_overhead_s = 0.0
        if benchmark_only and device.type == "cuda":
            torch.cuda.synchronize()
            w_t0 = time.perf_counter()
            model.train()
            w_imgs, w_masks = next(iter(train_loader))
            w_imgs = w_imgs.to(device, non_blocking=True)
            w_masks = w_masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                w_logits = model(w_imgs)
                w_loss = criterion(w_logits, w_masks)
            scaler.scale(w_loss).backward()
            optimizer.zero_grad(set_to_none=True)
            # Also warm up val batch shape
            model.eval()
            with torch.no_grad():
                for v_imgs, _ in val_loader:
                    v_imgs = v_imgs.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                        _ = model(v_imgs)
            torch.cuda.synchronize()
            warmup_overhead_s = time.perf_counter() - w_t0

        for epoch in range(1, max_epochs + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_t0 = time.perf_counter()

            model.train()
            train_loss_sum = 0.0
            n_train_batches = 0

            for imgs, masks in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=torch.float16):
                    logits = model(imgs)
                    loss = criterion(logits, masks)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss_sum += float(loss.item())
                n_train_batches += 1

            train_loss = train_loss_sum / max(n_train_batches, 1)
            val_loss, val_metrics, _ = validate_epoch(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                num_classes=num_classes,
                ignore_index=ignore_index,
                class_names=class_names,
                use_amp=use_amp,
            )

            current_lr = float(optimizer.param_groups[0]["lr"])
            if sched_name.lower() == "plateau":
                scheduler.step(val_metrics["mIoU"])
            else:
                scheduler.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            ep_time = time.perf_counter() - ep_t0
            epoch_times.append(ep_time)

            val_miou = val_metrics["mIoU"]
            improved = val_miou > best_val_miou
            if improved:
                best_val_miou = val_miou
                best_epoch = epoch
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                if not benchmark_only:
                    torch.save(
                        {
                            "arch": arch,
                            "spec": spec,
                            "epoch": epoch,
                            "best_val_mIoU": best_val_miou,
                            "model_state_dict": model.state_dict(),
                        },
                        ckpt_path,
                    )
            else:
                epochs_no_improve += 1

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_mIoU": round(val_miou, 5),
                "val_macro_dice": round(val_metrics["macro_dice"], 5),
                "lr": current_lr,
                "epoch_time_s": round(ep_time, 3),
            }
            history.append(row)

            if mlflow_ctx is not None:
                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_mIoU": val_miou,
                        "val_macro_dice": val_metrics["macro_dice"],
                        "lr": current_lr,
                        "epoch_time_s": ep_time,
                    },
                    step=epoch,
                )

            mark = " *" if improved else ""
            print(
                f"  Ep {epoch:02d}/{max_epochs:02d} | tr_loss={train_loss:.4f} | va_loss={val_loss:.4f} | "
                f"va_mIoU={val_miou:.4f} | va_Dice={val_metrics['macro_dice']:.4f} | "
                f"lr={current_lr:.2e} | {ep_time:.2f}s{mark}",
                flush=True,
            )

            if epochs_no_improve >= patience and not benchmark_only:
                print(f"  [Early Stopping] No Val mIoU improvement for {patience} epochs (best ep={best_epoch}).", flush=True)
                break

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
        )
        mean_ep_time = float(np.mean(epoch_times))

        if benchmark_only:
            print(
                f"\n=== 1-FULL-EPOCH BENCHMARK ({arch}) ===\n"
                f"  Steady-state 1 full epoch : {mean_ep_time:.2f} s\n"
                f"  One-time cuDNN/worker init: {warmup_overhead_s:.2f} s\n"
                f"  Peak GPU VRAM             : {peak_vram_mb:.1f} MB / 6141 MB\n"
                f"  Train batches             : {len(train_loader)} (batch_size={batch_size})\n"
                f"  Val batches               : {len(val_loader)}",
                flush=True,
            )
            return {
                "arch": arch,
                "epoch_time_s": round(mean_ep_time, 3),
                "warmup_overhead_s": round(warmup_overhead_s, 3),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "batch_size": batch_size,
            }

        # Reload best-val checkpoint and evaluate untouched Test full tiles
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        test_samples = split_data["samples"]["test"][:1] if smoke else split_data["samples"]["test"]
        preds_dir = ckpt_dir / "preds_test" / f"{run_tag}_{r_hash}"
        test_metrics, test_cm, latency_ms = evaluate_test_tiles_dl(
            model=model,
            test_samples=test_samples,
            stats_data=stats_data,
            use_imagenet=use_imagenet,
            patch_size=patch_size,
            rgb_to_idx=rgb_to_idx,
            class_names=class_names,
            num_classes=num_classes,
            ignore_index=ignore_index,
            device=device,
            use_amp=use_amp,
            save_preds_dir=preds_dir,
        )

        curve_dir = PROJECT_ROOT / cfg["outputs"]["figures_dir"] / ("smoke_dl" if smoke else "dl_curves")
        curve_path = curve_dir / f"{run_tag}_{r_hash}_curve.png"
        plot_learning_curve(history, title=f"{run_tag} ({ARCH_DISPLAY_NAMES.get(arch, arch)})", out_path=curve_path)

        print(
            f"  [BEST Ep {best_epoch}] Val mIoU={best_val_miou:.4f} | Test mIoU={test_metrics['mIoU']:.4f} | "
            f"Test Dice={test_metrics['macro_dice']:.4f} | mean_ep={mean_ep_time:.2f}s | "
            f"latency={latency_ms:.1f}ms/tile | peak_VRAM={peak_vram_mb:.0f}MB",
            flush=True,
        )

        record = {
            "config_hash": r_hash,
            "primary_tag": run_tag,
            "stage": stage_tag,
            "arch": arch,
            "display_name": ARCH_DISPLAY_NAMES.get(arch, arch),
            "family": "DL",
            "spec": spec,
            "params_count": params_count,
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "epoch_time_s": round(mean_ep_time, 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "latency_ms_per_tile": round(latency_ms, 2),
            "best_val_mIoU": round(best_val_miou, 6),
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "test_confusion_matrix": test_cm.tolist(),
            "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
            "preds_test_dir": str(preds_dir.relative_to(PROJECT_ROOT)),
            "curve_path": str(curve_path.relative_to(PROJECT_ROOT)),
            "history": history,
        }

        if mlflow_ctx is not None:
            mlflow.log_metrics(
                {
                    "best_val_mIoU": best_val_miou,
                    "best_epoch": best_epoch,
                    "test_mIoU": test_metrics["mIoU"],
                    "test_macro_dice": test_metrics["macro_dice"],
                    "test_pixel_accuracy": test_metrics["pixel_accuracy"],
                    "mean_epoch_time_s": mean_ep_time,
                    "latency_ms_per_tile": latency_ms,
                    "peak_vram_mb": peak_vram_mb,
                }
            )
            mlflow.log_artifact(str(curve_path), artifact_path="curves")

        reg = load_registry(reg_path)
        reg["runs_by_hash"][r_hash] = record
        reg["aliases"][run_tag] = r_hash
        save_registry(reg_path, reg)
        return record

    finally:
        if mlflow_ctx is not None:
            mlflow_ctx.__exit__(None, None, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arch",
        type=str,
        default="all",
        choices=["all", "pixel_mlp", "custom_unet", "se_unet", "resnet34_unet"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--loss", type=str, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--scheduler", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="1-epoch smoke test on tiny patch subset")
    parser.add_argument("--benchmark-one-epoch", action="store_true", help="Measure 1 full epoch on GPU")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        split_data = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)

    if args.benchmark_one_epoch:
        target_archs = ["pixel_mlp", "custom_unet", "se_unet", "resnet34_unet"] if args.arch == "all" else [args.arch]
        bench_results = []
        for a in target_archs:
            res = run_single_dl_experiment(
                cfg=cfg,
                split_data=split_data,
                stats_data=stats_data,
                arch=a,
                run_tag=f"bench_{a}",
                loss_name=args.loss or cfg["dl"]["default_loss"],
                opt_name=args.optimizer or cfg["dl"]["default_optimizer"],
                lr=args.lr or float(cfg["dl"]["default_lr"]),
                sched_name=args.scheduler or cfg["dl"]["default_scheduler"],
                max_epochs=1,
                patience=10,
                stage_tag="benchmark",
                smoke=False,
                benchmark_only=True,
                force=True,
            )
            bench_results.append(res)
        bench_out = PROJECT_ROOT / "cache" / "epoch_benchmark.json"
        with open(bench_out, "w", encoding="utf-8") as bf:
            json.dump(bench_results, bf, indent=2)
        print(f"\nSaved 1-full-epoch benchmark to {bench_out}", flush=True)
        return

    archs = ["pixel_mlp", "custom_unet", "se_unet", "resnet34_unet"] if args.arch == "all" else [args.arch]
    max_epochs = 1 if args.smoke else (args.epochs or int(cfg["dl"]["max_epochs"]))
    patience = int(cfg["dl"]["early_stopping_patience"])

    # If ablations already selected an even better setting for resnet34_unet on validation, inspect it
    ablation_summary_path = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "ablation_summary.json"
    ablation_best = None
    if ablation_summary_path.exists() and not args.smoke:
        with open(ablation_summary_path, "r", encoding="utf-8") as f:
            ablation_best = json.load(f).get("winning_config")

    for a in archs:
        use_loss = args.loss or cfg["dl"]["default_loss"]
        use_opt = args.optimizer or cfg["dl"]["default_optimizer"]
        use_lr = args.lr or float(cfg["dl"]["default_lr"])
        use_sched = args.scheduler or cfg["dl"]["default_scheduler"]

        if a == "resnet34_unet" and ablation_best and not any([args.loss, args.optimizer, args.lr, args.scheduler]):
            use_loss = ablation_best["loss"]
            use_opt = ablation_best["optimizer"]
            use_lr = float(ablation_best["lr"])
            use_sched = ablation_best["scheduler"]
            print(
                f"[INFO] Using validation-selected ablation config for ResNet-34 U-Net: "
                f"loss={use_loss}, opt={use_opt}, lr={use_lr}, sched={use_sched}",
                flush=True,
            )

        tag = args.tag or f"dl_{a}"
        run_single_dl_experiment(
            cfg=cfg,
            split_data=split_data,
            stats_data=stats_data,
            arch=a,
            run_tag=tag,
            loss_name=use_loss,
            opt_name=use_opt,
            lr=use_lr,
            sched_name=use_sched,
            max_epochs=max_epochs,
            patience=patience,
            stage_tag="dl_main",
            smoke=args.smoke,
            benchmark_only=False,
            force=args.force,
        )


if __name__ == "__main__":
    main()
