"""
Step 3: Joint Fine-Tuning of U-Net (ResNet-34) on Dubai MBRSC (2x replay) + 1,600 LandCover.ai patches.
- Initializes from the locked best Dubai ResNet-34 U-Net checkpoint (never overwrites original Dubai checkpoints or results.csv!)
- Prevents Catastrophic Forgetting via 2x Dubai replay + lower LR (1e-4) + dual-domain Val mIoU checkpoint selection
- Evaluates BOTH the original Dubai-only model (Zero-Shot baseline) and the new Universal model on:
    (a) Untouched Dubai Test (Tile 1, 9 full tiles)
    (b) Untouched LandCover.ai Test (200 patches from 6 unseen Polish orthophoto maps)
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.losses import build_loss
from src.core.models import build_model, count_trainable_parameters
from src.baseline.train_dl import evaluate_test_tiles_dl, load_registry, validate_epoch
from src.core.utils import (
    PROJECT_ROOT,
    ensure_dir,
    get_class_definitions,
    load_config,
    set_seed,
)


def set_windows_keep_awake(enable: bool) -> None:
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState((ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS)
    except Exception:
        pass


def plot_universal_curves(history: List[Dict[str, Any]], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    eps = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].plot(eps, [h["train_loss"] for h in history], label="Joint Train Loss", marker="o", markersize=3)
    axes[0].plot(eps, [h["dubai_val_loss"] for h in history], label="Dubai Val Loss", marker="s", markersize=3)
    axes[0].plot(eps, [h["lc_val_loss"] for h in history], label="LandCover.ai Val Loss", marker="^", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CE + Dice Loss")
    axes[0].set_title("Universal Joint Fine-Tuning — Losses")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(eps, [h["dubai_val_mIoU"] for h in history], label="Dubai Val mIoU", color="#2B6CB0", marker="o", markersize=3)
    axes[1].plot(eps, [h["lc_val_mIoU"] for h in history], label="LandCover.ai Val mIoU", color="#38A169", marker="s", markersize=3)
    axes[1].plot(eps, [h["combined_val_mIoU"] for h in history], label="Combined Mean Val mIoU", color="#D69E2E", linewidth=2.2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU")
    axes[1].set_title("Dual-Domain Validation mIoU (Anti-Forgetting)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def plot_domain_shift_comparison(
    dubai_only_dubai: Dict[str, Any],
    dubai_only_lc: Dict[str, Any],
    univ_dubai: Dict[str, Any],
    univ_lc: Dict[str, Any],
    class_names: List[str],
    out_path: Path,
) -> None:
    """Bar chart comparing Dubai-Only vs Universal ResNet-34 on both Dubai Test and LandCover.ai Test."""
    ensure_dir(out_path.parent)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Overall Test mIoU on both domains
    labels = ["Dubai Test (Unseen Tile 1)", "LandCover.ai Test (6 Unseen Maps)"]
    x = np.arange(len(labels))
    w = 0.34
    v_old = [dubai_only_dubai["mIoU"], dubai_only_lc["mIoU"]]
    v_new = [univ_dubai["mIoU"], univ_lc["mIoU"]]

    b1 = axes[0].bar(x - w / 2, v_old, width=w, label="ResNet-34 (Dubai Only)", color="#718096")
    b2 = axes[0].bar(x + w / 2, v_new, width=w, label="ResNet-34 Universal (Dubai + LC)", color="#2B6CB0")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Test mIoU")
    axes[0].set_title("Domain Shift vs. Joint Fine-Tuning (Anti-Forgetting)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Per-class IoU on LandCover.ai Test (Zero-Shot vs Universal)
    xc = np.arange(len(class_names))
    lc_old = [dubai_only_lc["per_class"][c]["iou"] for c in class_names]
    lc_new = [univ_lc["per_class"][c]["iou"] for c in class_names]
    axes[1].bar(xc - w / 2, lc_old, width=w, label="Zero-Shot (Dubai Only)", color="#E53E3E", alpha=0.8)
    axes[1].bar(xc + w / 2, lc_new, width=w, label="Universal (Dubai + LC)", color="#38A169", alpha=0.9)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(class_names)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("LandCover.ai Test IoU")
    axes[1].set_title("Per-Class Generalization on LandCover.ai Test")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        dubai_split = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)
    with open(PROJECT_ROOT / "cache" / "landcover_split.json", "r", encoding="utf-8") as f:
        lc_split = json.load(f)

    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])
    patch_size = int(cfg["data"]["patch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Locate locked Dubai ResNet-34 U-Net best checkpoint
    reg = load_registry(PROJECT_ROOT / cfg["dl"]["registry_file"])
    dubai_hash = reg["aliases"]["dl_resnet34_unet"]
    dubai_rec = reg["runs_by_hash"][dubai_hash]
    dubai_ckpt_path = PROJECT_ROOT / dubai_rec["checkpoint_path"]
    print(f"Initializing Universal model from locked Dubai checkpoint: {dubai_ckpt_path}", flush=True)

    imnet_mean = stats_data["imagenet_rgb_mean"]
    imnet_std = stats_data["imagenet_rgb_std"]

    # Build joint balanced Train dataset: 2x Dubai replay (810) + 1,600 LandCover.ai = 2,410 patches/epoch
    dubai_train_recs = dubai_split["cached_patches"]["train"]
    lc_train_recs = lc_split["cached_patches"]["train"]
    joint_train_recs = dubai_train_recs * 2 + lc_train_recs
    print(
        f"Joint Train patches: {len(joint_train_recs)} "
        f"({len(dubai_train_recs)}x2={len(dubai_train_recs)*2} Dubai replay + {len(lc_train_recs)} LandCover.ai)",
        flush=True,
    )

    batch_size = int(cfg["dl"]["batch_size"])
    num_workers = int(cfg["dl"]["num_workers"])
    pin_mem = bool(cfg["dl"]["pin_memory"])
    persist = bool(cfg["dl"]["persistent_workers"] and num_workers > 0)

    train_loader = DataLoader(
        CachedPatchDataset(joint_train_recs, mean=imnet_mean, std=imnet_std, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
        drop_last=True,
    )
    dubai_val_loader = DataLoader(
        CachedPatchDataset(dubai_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
        drop_last=False,
    )
    lc_val_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["val"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persist,
        drop_last=False,
    )
    lc_test_loader = DataLoader(
        CachedPatchDataset(lc_split["cached_patches"]["test"], mean=imnet_mean, std=imnet_std, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
        drop_last=False,
    )

    model = build_model("resnet34_unet", num_classes=num_classes).to(device)
    ckpt_init = torch.load(dubai_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt_init["model_state_dict"])

    criterion = build_loss("ce_dice", num_classes=num_classes, ignore_index=ignore_index, device=str(device))

    # Step A: Measure Zero-Shot Domain Shift of the untouched Dubai-only model on LandCover.ai Test!
    print("\n[Baseline] Measuring Zero-Shot performance of Dubai-only ResNet-34 U-Net on LandCover.ai Test...", flush=True)
    _, dubai_only_lc_test, _ = validate_epoch(
        model, lc_test_loader, criterion, device, num_classes, ignore_index, class_names, use_amp=True
    )
    print(
        f"  Dubai-only ResNet-34 -> Dubai Test mIoU={dubai_rec['test_metrics']['mIoU']:.4f} | "
        f"LandCover.ai Test Zero-Shot mIoU={dubai_only_lc_test['mIoU']:.4f} (Dice={dubai_only_lc_test['macro_dice']:.4f})",
        flush=True,
    )

    # Step B: Joint Fine-Tuning (20 epochs, gentle LR=1e-4, AdamW, Cosine, patience=8)
    max_epochs = 20
    patience = 8
    lr = 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_ckpt = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "dl_resnet34_unet_universal_best.pt"
    fig_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "universal")

    best_combined = -1.0
    best_epoch = 0
    best_dubai_val = {}
    best_lc_val = {}
    no_improve = 0
    history: List[Dict[str, Any]] = []

    mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["project"]["mlflow_experiment"])

    set_windows_keep_awake(True)
    t_all0 = time.perf_counter()
    try:
        with mlflow.start_run(run_name="dl_resnet34_unet_universal_dubai_landcover"):
            mlflow.set_tags(
                {
                    "stage": "universal_finetune",
                    "model_type": "U-Net (ResNet-34) Universal",
                    "data_version": "dubai_v1+landcover_2k",
                }
            )
            mlflow.log_params(
                {
                    "init_from": str(dubai_ckpt_path.name),
                    "dubai_train_patches": len(dubai_train_recs),
                    "dubai_replay_factor": 2,
                    "landcover_train_patches": len(lc_train_recs),
                    "lr": lr,
                    "optimizer": "adamw",
                    "loss": "ce_dice",
                    "max_epochs": max_epochs,
                    "batch_size": batch_size,
                }
            )
            mlflow.log_metric("zeroshot_landcover_test_mIoU", dubai_only_lc_test["mIoU"])

            for epoch in range(1, max_epochs + 1):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                model.train()
                tr_loss_sum = 0.0
                n_b = 0
                for imgs, masks in train_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    masks = masks.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        logits = model(imgs)
                        loss = criterion(logits, masks)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    tr_loss_sum += float(loss.item())
                    n_b += 1

                tr_loss = tr_loss_sum / max(n_b, 1)
                d_loss, d_val_m, _ = validate_epoch(
                    model, dubai_val_loader, criterion, device, num_classes, ignore_index, class_names, use_amp=True
                )
                l_loss, l_val_m, _ = validate_epoch(
                    model, lc_val_loader, criterion, device, num_classes, ignore_index, class_names, use_amp=True
                )
                cur_lr = float(optimizer.param_groups[0]["lr"])
                scheduler.step()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                ep_s = time.perf_counter() - t0

                comb_miou = 0.5 * d_val_m["mIoU"] + 0.5 * l_val_m["mIoU"]
                improved = comb_miou > best_combined
                if improved:
                    best_combined = comb_miou
                    best_epoch = epoch
                    best_dubai_val = d_val_m
                    best_lc_val = l_val_m
                    no_improve = 0
                    torch.save(
                        {
                            "arch": "resnet34_unet",
                            "epoch": epoch,
                            "best_combined_val_mIoU": best_combined,
                            "dubai_val_mIoU": d_val_m["mIoU"],
                            "landcover_val_mIoU": l_val_m["mIoU"],
                            "model_state_dict": model.state_dict(),
                        },
                        out_ckpt,
                    )
                else:
                    no_improve += 1

                row = {
                    "epoch": epoch,
                    "train_loss": round(tr_loss, 5),
                    "dubai_val_loss": round(d_loss, 5),
                    "lc_val_loss": round(l_loss, 5),
                    "dubai_val_mIoU": round(d_val_m["mIoU"], 5),
                    "lc_val_mIoU": round(l_val_m["mIoU"], 5),
                    "combined_val_mIoU": round(comb_miou, 5),
                    "lr": cur_lr,
                    "epoch_time_s": round(ep_s, 2),
                }
                history.append(row)
                mlflow.log_metrics(
                    {
                        "train_loss": tr_loss,
                        "dubai_val_mIoU": d_val_m["mIoU"],
                        "lc_val_mIoU": l_val_m["mIoU"],
                        "combined_val_mIoU": comb_miou,
                        "epoch_time_s": ep_s,
                    },
                    step=epoch,
                )

                mark = " *" if improved else ""
                print(
                    f"  Ep {epoch:02d}/{max_epochs:02d} | tr={tr_loss:.4f} | Dubai Val mIoU={d_val_m['mIoU']:.4f} | "
                    f"LC Val mIoU={l_val_m['mIoU']:.4f} | Comb={comb_miou:.4f} | lr={cur_lr:.2e} | {ep_s:.1f}s{mark}",
                    flush=True,
                )

                if no_improve >= patience:
                    print(f"  [Early Stopping] No combined Val mIoU improvement for {patience} epochs (best ep={best_epoch}).", flush=True)
                    break

            # Reload best Universal checkpoint and evaluate BOTH untouched Test splits
            best_ckpt = torch.load(out_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(best_ckpt["model_state_dict"])

            univ_dubai_test, _, dubai_latency_ms = evaluate_test_tiles_dl(
                model=model,
                test_samples=dubai_split["samples"]["test"],
                stats_data=stats_data,
                use_imagenet=True,
                patch_size=patch_size,
                rgb_to_idx=rgb_to_idx,
                class_names=class_names,
                num_classes=num_classes,
                ignore_index=ignore_index,
                device=device,
                use_amp=True,
                save_preds_dir=None,
            )
            _, univ_lc_test, _ = validate_epoch(
                model, lc_test_loader, criterion, device, num_classes, ignore_index, class_names, use_amp=True
            )

            total_s = time.perf_counter() - t_all0
            plot_universal_curves(history, fig_dir / "universal_training_curves.png")
            plot_domain_shift_comparison(
                dubai_rec["test_metrics"],
                dubai_only_lc_test,
                univ_dubai_test,
                univ_lc_test,
                class_names,
                fig_dir / "domain_shift_comparison.png",
            )

            mlflow.log_metrics(
                {
                    "best_combined_val_mIoU": best_combined,
                    "universal_dubai_test_mIoU": univ_dubai_test["mIoU"],
                    "universal_dubai_test_dice": univ_dubai_test["macro_dice"],
                    "universal_landcover_test_mIoU": univ_lc_test["mIoU"],
                    "universal_landcover_test_dice": univ_lc_test["macro_dice"],
                    "total_train_time_s": total_s,
                }
            )
            mlflow.log_artifacts(str(fig_dir), artifact_path="universal")

            result_payload = {
                "model_key": "dl_resnet34_universal",
                "display_name": "U-Net (ResNet-34) Universal [Dubai + LandCover.ai]",
                "short_name": "U-Net (ResNet-34) Universal",
                "arch": "resnet34_unet",
                "checkpoint_path": str(out_ckpt.relative_to(PROJECT_ROOT)),
                "params_count": count_trainable_parameters(model),
                "best_epoch": best_epoch,
                "epochs_ran": len(history),
                "total_train_time_s": round(total_s, 1),
                "dubai_latency_ms_per_tile": round(dubai_latency_ms, 2),
                "best_combined_val_mIoU": round(best_combined, 5),
                "best_dubai_val_mIoU": round(best_dubai_val["mIoU"], 5),
                "best_landcover_val_mIoU": round(best_lc_val["mIoU"], 5),
                "dubai_only_baseline": {
                    "dubai_test_mIoU": dubai_rec["test_metrics"]["mIoU"],
                    "landcover_test_zeroshot_mIoU": dubai_only_lc_test["mIoU"],
                    "landcover_test_zeroshot_metrics": dubai_only_lc_test,
                },
                "universal_dubai_test_metrics": univ_dubai_test,
                "universal_landcover_test_metrics": univ_lc_test,
                "history": history,
            }
            out_json = PROJECT_ROOT / cfg["dl"]["checkpoints_dir"] / "universal_results.json"
            out_json.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

            print("\n=== UNIVERSAL JOINT FINE-TUNING FINAL SUMMARY ===", flush=True)
            print(f"  Total time                 : {total_s/60:.1f} min (best ep={best_epoch}/{len(history)})", flush=True)
            print(f"  Dubai Test mIoU            : {dubai_rec['test_metrics']['mIoU']:.4f} (Dubai-only) -> {univ_dubai_test['mIoU']:.4f} (Universal)", flush=True)
            print(f"  LandCover.ai Test mIoU     : {dubai_only_lc_test['mIoU']:.4f} (Zero-Shot)  -> {univ_lc_test['mIoU']:.4f} (Universal)", flush=True)
            print(f"  LandCover.ai Test Dice     : {dubai_only_lc_test['macro_dice']:.4f} (Zero-Shot)  -> {univ_lc_test['macro_dice']:.4f} (Universal)", flush=True)
            print(f"  Saved checkpoint & metrics : {out_ckpt} | {out_json}", flush=True)
    finally:
        set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
