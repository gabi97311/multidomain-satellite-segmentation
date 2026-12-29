"""Step 6 (Pipeline 4): One-factor-at-a-time 20-epoch ablations on ResNet-34 U-Net (chosen strictly on Val mIoU)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import build_dataloaders
from src.baseline.train_dl import run_single_dl_experiment
from src.core.utils import PROJECT_ROOT, ensure_dir, load_config


def plot_ablation_results(axes_records: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """Plot 2x2 summary bar chart of Validation mIoU across all 4 ablation axes."""
    ensure_dir(out_path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    titles = [
        ("loss", "Factor 1: Loss Function"),
        ("optimizer", "Factor 2: Optimizer"),
        ("lr", "Factor 3: Learning Rate"),
        ("scheduler", "Factor 4: LR Schedule"),
    ]
    colors = ["#2B6CB0", "#2F855A", "#D69E2E", "#805AD5"]

    for ax, (key, title), col in zip(axes.flatten(), titles, colors):
        items = axes_records.get(key, [])
        labels = [it["label"] for it in items]
        vals = [it["val_mIoU"] for it in items]
        bars = ax.bar(labels, vals, color=col, alpha=0.85)
        if vals:
            best_i = int(np.argmax(vals))
            bars[best_i].set_edgecolor("#E53E3E")
            bars[best_i].set_linewidth(2.5)
            ax.set_ylim(max(0.0, min(vals) - 0.08), min(1.0, max(vals) + 0.06))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.4f}", ha="center", fontsize=9)
        ax.set_ylabel("Best Validation mIoU")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("ResNet-34 U-Net One-Factor-at-a-Time Ablation Study (20 Epochs, Val mIoU)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="1-epoch smoke test of ablation runner")
    parser.add_argument("--skip-schedules", action="store_true", help="Skip Axis 4 schedules if time is tight")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        split_data = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["stats_file"], "r", encoding="utf-8") as f:
        stats_data = json.load(f)

    ep = 1 if args.smoke else int(cfg["dl"]["ablation_epochs"])
    patience = int(cfg["dl"]["early_stopping_patience"])

    # Build persistent DataLoader workers ONCE and reuse across all ResNet-34 ablation runs
    shared_loaders = build_dataloaders(
        split_data=split_data,
        stats_data=stats_data,
        use_imagenet_stats=True,
        batch_size=int(cfg["dl"]["batch_size"]),
        num_workers=0 if args.smoke else int(cfg["dl"]["num_workers"]),
        pin_memory=bool(cfg["dl"]["pin_memory"]),
        persistent_workers=bool(cfg["dl"]["persistent_workers"]),
        smoke=args.smoke,
    )

    base_opt = "adamw"
    base_lr = 3e-4
    base_sched = "cosine"

    axes_records: Dict[str, List[Dict[str, Any]]] = {
        "loss": [],
        "optimizer": [],
        "lr": [],
        "scheduler": [],
    }

    # --- Factor 1: Loss Function (CE, Weighted CE, Dice, CE+Dice) ---
    losses = ["ce", "ce_dice"] if args.smoke else ["ce", "weighted_ce", "dice", "ce_dice"]
    for loss_name in losses:
        rec = run_single_dl_experiment(
            cfg=cfg,
            split_data=split_data,
            stats_data=stats_data,
            arch="resnet34_unet",
            run_tag=f"abl_loss_{loss_name}",
            loss_name=loss_name,
            opt_name=base_opt,
            lr=base_lr,
            sched_name=base_sched,
            max_epochs=ep,
            patience=patience,
            stage_tag="ablation_loss",
            smoke=args.smoke,
            force=args.force,
            shared_loaders=shared_loaders,
        )
        axes_records["loss"].append(
            {"label": loss_name, "val_mIoU": rec["best_val_mIoU"], "config_hash": rec["config_hash"]}
        )

    best_loss = max(axes_records["loss"], key=lambda x: x["val_mIoU"])["label"]
    print(f"\n>>> [Ablation Axis 1 Winner] Best Loss on Validation: {best_loss}", flush=True)

    # --- Factor 2: Optimizer (Adam, AdamW, SGD+momentum; including 1e-2 for SGD as specified) ---
    opt_candidates = (
        [("adamw", 3e-4), ("sgd", 1e-2)]
        if args.smoke
        else [("adam", 3e-4), ("adamw", 3e-4), ("sgd", 3e-4), ("sgd", 1e-2)]
    )
    for opt_name, opt_lr in opt_candidates:
        lbl = f"{opt_name}@{opt_lr:g}"
        rec = run_single_dl_experiment(
            cfg=cfg,
            split_data=split_data,
            stats_data=stats_data,
            arch="resnet34_unet",
            run_tag=f"abl_opt_{opt_name}_lr{opt_lr:g}",
            loss_name=best_loss,
            opt_name=opt_name,
            lr=opt_lr,
            sched_name=base_sched,
            max_epochs=ep,
            patience=patience,
            stage_tag="ablation_optimizer",
            smoke=args.smoke,
            force=args.force,
            shared_loaders=shared_loaders,
        )
        axes_records["optimizer"].append(
            {
                "label": lbl,
                "optimizer": opt_name,
                "lr": opt_lr,
                "val_mIoU": rec["best_val_mIoU"],
                "config_hash": rec["config_hash"],
            }
        )

    best_opt_entry = max(axes_records["optimizer"], key=lambda x: x["val_mIoU"])
    best_opt = best_opt_entry["optimizer"]
    print(f"\n>>> [Ablation Axis 2 Winner] Best Optimizer on Validation: {best_opt} ({best_opt_entry['label']})", flush=True)

    # --- Factor 3: Learning Rate (1e-4, 3e-4, 1e-3, plus 1e-2 for SGD) ---
    lr_list = [1e-4, 3e-4] if args.smoke else [1e-4, 3e-4, 1e-3]
    if best_opt == "sgd" and 1e-2 not in lr_list:
        lr_list.append(1e-2)

    for cand_lr in lr_list:
        rec = run_single_dl_experiment(
            cfg=cfg,
            split_data=split_data,
            stats_data=stats_data,
            arch="resnet34_unet",
            run_tag=f"abl_lr_{best_opt}_{cand_lr:g}",
            loss_name=best_loss,
            opt_name=best_opt,
            lr=cand_lr,
            sched_name=base_sched,
            max_epochs=ep,
            patience=patience,
            stage_tag="ablation_lr",
            smoke=args.smoke,
            force=args.force,
            shared_loaders=shared_loaders,
        )
        axes_records["lr"].append(
            {"label": f"{cand_lr:g}", "lr": cand_lr, "val_mIoU": rec["best_val_mIoU"], "config_hash": rec["config_hash"]}
        )

    best_lr = float(max(axes_records["lr"], key=lambda x: x["val_mIoU"])["lr"])
    print(f"\n>>> [Ablation Axis 3 Winner] Best LR on Validation: {best_lr:g}", flush=True)

    # --- Factor 4: LR Schedule (constant, linear, cosine, plateau) ---
    best_sched = base_sched
    if not args.skip_schedules:
        sched_list = ["constant", "cosine"] if args.smoke else ["constant", "linear", "cosine", "plateau"]
        for sched_name in sched_list:
            rec = run_single_dl_experiment(
                cfg=cfg,
                split_data=split_data,
                stats_data=stats_data,
                arch="resnet34_unet",
                run_tag=f"abl_sched_{sched_name}",
                loss_name=best_loss,
                opt_name=best_opt,
                lr=best_lr,
                sched_name=sched_name,
                max_epochs=ep,
                patience=patience,
                stage_tag="ablation_scheduler",
                smoke=args.smoke,
                force=args.force,
                shared_loaders=shared_loaders,
            )
            axes_records["scheduler"].append(
                {"label": sched_name, "val_mIoU": rec["best_val_mIoU"], "config_hash": rec["config_hash"]}
            )
        best_sched = max(axes_records["scheduler"], key=lambda x: x["val_mIoU"])["label"]
        print(f"\n>>> [Ablation Axis 4 Winner] Best Scheduler on Validation: {best_sched}", flush=True)

    summary = {
        "smoke": args.smoke,
        "epochs_per_run": ep,
        "winning_config": {
            "loss": best_loss,
            "optimizer": best_opt,
            "lr": best_lr,
            "scheduler": best_sched,
        },
        "axes": axes_records,
    }

    out_dir = ensure_dir(
        PROJECT_ROOT / ("checkpoints/smoke_dl" if args.smoke else cfg["dl"]["checkpoints_dir"])
    )
    out_json = out_dir / "ablation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig_path = (
        PROJECT_ROOT
        / cfg["outputs"]["figures_dir"]
        / ("smoke_dl" if args.smoke else "ablations")
        / "resnet34_unet_ablations.png"
    )
    plot_ablation_results(axes_records, fig_path)
    print(f"\nSaved ablation summary to {out_json} and chart to {fig_path}", flush=True)


if __name__ == "__main__":
    main()
