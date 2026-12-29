"""
Generate dataset sample collages (RGB photo + Ground-Truth mask + Overlay) for all 5 dataset groups
AND dedicated per-step improvement charts (v1->v2, v2->v3, v3->v4, v4->v5, full 5x6 evolution)
strictly from measured figures/presentation/stage_metrics.json and real cached patches.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.finetune.refine_omni_waves import load_dir_records
from src.core.utils import PROJECT_ROOT, decode_mask_to_rgb, ensure_dir, get_class_definitions, load_config


def save_5class_dataset_collage(
    samples: List[Tuple[str, np.ndarray, np.ndarray]],
    idx_to_rgb: Dict[int, Tuple[int, int, int]],
    class_names: List[str],
    class_hex: List[str],
    title: str,
    out_path: Path,
) -> None:
    """2 rows x 3 columns: Satellite RGB | Ground-Truth Mask | Overlay."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(10.2, 3.35 * len(samples)))
    if len(samples) == 1:
        axes = np.array([axes])
    for r_i, (row_lbl, img_rgb, msk_idx) in enumerate(samples):
        m_rgb = decode_mask_to_rgb(msk_idx, idx_to_rgb)
        blend = cv2.addWeighted(img_rgb, 0.48, m_rgb, 0.52, 0)
        axes[r_i, 0].imshow(img_rgb)
        axes[r_i, 0].set_ylabel(row_lbl, fontsize=9.5, fontweight="bold")
        axes[r_i, 1].imshow(m_rgb)
        axes[r_i, 2].imshow(blend)
        if r_i == 0:
            axes[r_i, 0].set_title("Снимок (RGB)", fontsize=10.5, fontweight="bold")
            axes[r_i, 1].set_title("Маска разметки (GT)", fontsize=10.5, fontweight="bold")
            axes[r_i, 2].set_title("Наложение", fontsize=10.5, fontweight="bold")
        for c in range(3):
            axes[r_i, c].set_xticks([])
            axes[r_i, c].set_yticks([])

    patches = [mpatches.Patch(color=h, label=c) for c, h in zip(class_names, class_hex)]
    fig.legend(handles=patches, loc="upper center", ncol=5, fontsize=9.2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.06)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_binary_dataset_collage(
    samples: List[Tuple[str, np.ndarray, np.ndarray]],
    pos_code: int,
    pos_rgb: Tuple[int, int, int],
    pos_label: str,
    pos_hex: str,
    title: str,
    out_path: Path,
) -> None:
    """2 rows x 3 columns for partial-label binary datasets (Massachusetts Roads / DeepGlobe+WaterBodies)."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(10.2, 3.35 * len(samples)))
    for r_i, (row_lbl, img_rgb, msk_enc) in enumerate(samples):
        m_rgb = np.full_like(img_rgb, 30)
        m_rgb[msk_enc == pos_code] = np.array(pos_rgb, dtype=np.uint8)
        m_rgb[msk_enc == 255] = np.array([155, 155, 155], dtype=np.uint8)
        blend = img_rgb.copy()
        pos_m = msk_enc == pos_code
        blend[pos_m] = (0.35 * img_rgb[pos_m] + 0.65 * np.array(pos_rgb)).astype(np.uint8)

        axes[r_i, 0].imshow(img_rgb)
        axes[r_i, 0].set_ylabel(row_lbl, fontsize=9.5, fontweight="bold")
        axes[r_i, 1].imshow(m_rgb)
        axes[r_i, 2].imshow(blend)
        if r_i == 0:
            axes[r_i, 0].set_title("Снимок (RGB)", fontsize=10.5, fontweight="bold")
            axes[r_i, 1].set_title("Бинарная маска (GT)", fontsize=10.5, fontweight="bold")
            axes[r_i, 2].set_title("Наложение", fontsize=10.5, fontweight="bold")
        for c in range(3):
            axes[r_i, c].set_xticks([])
            axes[r_i, c].set_yticks([])

    patches = [
        mpatches.Patch(color=pos_hex, label=pos_label),
        mpatches.Patch(color="#1E1E1E", label="Фон (Non-target)"),
        mpatches.Patch(color="#9B9B9B", label="Игнорируемые края"),
    ]
    fig.legend(handles=patches, loc="upper center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.06)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def pick_rich_5class(records: List[Dict[str, Any]], key_fn, n: int = 2) -> List[Tuple[np.ndarray, np.ndarray]]:
    scored = []
    for r in records[:250]:
        m = np.load(PROJECT_ROOT / r["msk_npy"])
        scored.append((key_fn(m), r))
    scored.sort(key=lambda t: -t[0])
    out = []
    # Pick well-spaced top examples so they come from different scenes
    step = max(1, min(12, len(scored) // (n + 1)))
    for i in range(n):
        rec = scored[min(i * step, len(scored) - 1)][1]
        out.append((np.load(PROJECT_ROOT / rec["img_npy"]), np.load(PROJECT_ROOT / rec["msk_npy"])))
    return out


def plot_step_bar(
    before_lbl: str,
    after_lbl: str,
    metric_labels: List[str],
    before_vals: List[float],
    after_vals: List[float],
    title: str,
    after_color: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    x = np.arange(len(metric_labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, before_vals, width=w, label=before_lbl, color="#94A3B8")
    b2 = ax.bar(x + w / 2, after_vals, width=w, label=after_lbl, color=after_color)

    for b, v in zip(b1, before_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", fontsize=9.5, color="#475569")
    for b, vb, va in zip(b2, before_vals, after_vals):
        diff = va - vb
        sign = "+" if diff >= 0 else ""
        col = "#047857" if diff >= -0.005 else "#B91C1C"
        ax.text(b.get_x() + b.get_width() / 2, va + 0.014, f"{va:.3f}\n({sign}{diff:.3f})", ha="center", fontsize=9.2, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, min(1.06, max(max(before_vals), max(after_vals)) + 0.16))
    ax.set_ylabel("Test IoU / mIoU", fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=185)
    plt.close(fig)


def plot_full_evolution_heatmap(sm: Dict[str, Any], out_path: Path) -> None:
    versions = [
        ("v1", "v1: Базовая (только Dubai)"),
        ("v2", "v2: Universal (+LandCover.ai)"),
        ("v3", "v3: Pro (+LoveDA Urban)"),
        ("v4", "v4: Road+ (+Mass. Roads)"),
        ("v5", "v5: Omni (+DeepGlobe & Water)"),
    ]
    col_names = [
        "Dubai Test\n(mIoU)",
        "LandCover.ai\nЕвропа (mIoU)",
        "LoveDA\nГорода (mIoU)",
        "Massachusetts\nДороги (IoU)",
        "DeepGlobe 0.5м\nВода (IoU)",
        "Water Bodies\nОзёра/реки (IoU)",
    ]
    mat = np.zeros((len(versions), len(col_names)), dtype=np.float64)
    for i, (k, _) in enumerate(versions):
        r = sm[k]
        mat[i] = [
            r["dubai"]["mIoU"],
            r["landcover"]["mIoU"],
            r["loveda"]["mIoU"],
            r["mass_road_iou"],
            r["dg_water_iou"],
            r["wb_water_iou"],
        ]

    fig, ax = plt.subplots(figsize=(12.8, 4.9))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=col_names,
        yticklabels=[lbl for _, lbl in versions],
        vmin=0.10,
        vmax=0.80,
        ax=ax,
        cbar_kws={"label": "Test IoU / mIoU (единый протокол, без TTA)"},
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title("Пошаговая эволюция модели через 5 поколений и 6 независимых тестов", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=9.8)
    ax.tick_params(axis="y", labelsize=10.2, rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=185)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    class_names, _, idx_to_rgb = get_class_definitions(cfg)
    classes_cfg = cfg["data"]["classes"]
    class_hex = [(classes_cfg[i] if i in classes_cfg else classes_cfg[str(i)])["hex"] for i in range(len(class_names))]

    out_ds = ensure_dir(PROJECT_ROOT / "figures" / "presentation" / "datasets")
    out_st = ensure_dir(PROJECT_ROOT / "figures" / "presentation" / "stages")

    # 1. Dataset sample collages (RGB + GT Mask + Overlay)
    dubai_s = json.load(open(PROJECT_ROOT / "split.json", encoding="utf-8"))["cached_patches"]["train"]
    db_picks = pick_rich_5class(dubai_s, lambda m: min((m == 0).sum(), 40000) + min((m == 2).sum(), 30000) + min((m == 4).sum(), 40000), 2)
    save_5class_dataset_collage(
        [("Район Дубая #1", db_picks[0][0], db_picks[0][1]), ("Район Дубая #2", db_picks[1][0], db_picks[1][1])],
        idx_to_rgb, class_names, class_hex, "Примеры данных: Dubai MBRSC (512×512)", out_ds / "ds_01_dubai.png",
    )

    lc_s = json.load(open(PROJECT_ROOT / "cache/landcover_split.json", encoding="utf-8"))["cached_patches"]["train"]
    lc_picks = pick_rich_5class(lc_s, lambda m: min((m == 0).sum(), 25000) + min((m == 2).sum(), 25000) + min((m == 3).sum(), 40000), 2)
    save_5class_dataset_collage(
        [("Карта Польши #1", lc_picks[0][0], lc_picks[0][1]), ("Карта Польши #2", lc_picks[1][0], lc_picks[1][1])],
        idx_to_rgb, class_names, class_hex, "Примеры данных: LandCover.ai (Европа, 25–50 см/пикс)", out_ds / "ds_02_landcover.png",
    )

    lv_s = json.load(open(PROJECT_ROOT / "cache/loveda_split.json", encoding="utf-8"))["cached_patches"]["train"]
    lv_picks = pick_rich_5class(lv_s, lambda m: min((m == 0).sum(), 50000) + min((m == 2).sum(), 25000) + min((m == 3).sum(), 30000), 2)
    save_5class_dataset_collage(
        [("Городской квартал #1", lv_picks[0][0], lv_picks[0][1]), ("Городской квартал #2", lv_picks[1][0], lv_picks[1][1])],
        idx_to_rgb, class_names, class_hex, "Примеры данных: LoveDA Urban (многоэтажки, 30 см/пикс)", out_ds / "ds_03_loveda.png",
    )

    rp_s = json.load(open(PROJECT_ROOT / "cache/roadplus_split.json", encoding="utf-8"))["mass_roads"]["train"]
    mr_picks = pick_rich_5class(rp_s, lambda m: int((m == 11).sum()) if (m != 255).mean() > 0.92 else 0, 2)
    save_binary_dataset_collage(
        [("Уличная сеть #1", mr_picks[0][0], mr_picks[0][1]), ("Уличная сеть #2", mr_picks[1][0], mr_picks[1][1])],
        pos_code=11, pos_rgb=(110, 193, 228), pos_label="Дороги (Road)", pos_hex="#6EC1E4",
        title="Примеры данных: Massachusetts Roads (дороги под деревьями, 1 м/пикс)", out_path=out_ds / "ds_04_massroads.png",
    )

    om_s = json.load(open(PROJECT_ROOT / "cache/omni_water_split.json", encoding="utf-8"))["deepglobe_water"]["train"]
    wb_s = load_dir_records(PROJECT_ROOT / "cache/world_water_patches_512/train", "world_water")
    dg_pick = pick_rich_5class(om_s, lambda m: int((m == 21).sum()) if 0.20 < (m == 21).mean() < 0.70 else 0, 1)[0]
    wb_pick = pick_rich_5class(wb_s, lambda m: int((m == 21).sum()) if 0.25 < (m == 21).mean() < 0.65 else 0, 1)[0]
    save_binary_dataset_collage(
        [("DeepGlobe 0.5м (Maxar)", dg_pick[0], dg_pick[1]), ("Global Water Bodies", wb_pick[0], wb_pick[1])],
        pos_code=21, pos_rgb=(226, 169, 41), pos_label="Водные объекты (Water)", pos_hex="#E2A929",
        title="Примеры данных: DeepGlobe 0.5м + Water Bodies (озёра, реки, побережья)", out_path=out_ds / "ds_05_water.png",
    )

    # 2. Per-step improvement bar charts strictly from stage_metrics.json
    sm = json.load(open(PROJECT_ROOT / "figures/presentation/stage_metrics.json", encoding="utf-8"))

    # Step 1: v1 -> v2 (+LandCover.ai)
    plot_step_bar(
        "До: v1 (только Dubai)", "После: v2 Universal (+LandCover.ai)",
        ["LandCover.ai\nTest mIoU", "LandCover\nBuilding IoU", "LandCover\nRoad IoU", "Dubai Test\nmIoU (контроль)", "Dubai\nBuilding IoU"],
        [sm["v1"]["landcover"]["mIoU"], sm["v1"]["landcover"]["Building"], sm["v1"]["landcover"]["Road"], sm["v1"]["dubai"]["mIoU"], sm["v1"]["dubai"]["Building"]],
        [sm["v2"]["landcover"]["mIoU"], sm["v2"]["landcover"]["Building"], sm["v2"]["landcover"]["Road"], sm["v2"]["dubai"]["mIoU"], sm["v2"]["dubai"]["Building"]],
        "Эффект Шага 1 (+LandCover.ai): рост на Европе в 3,5× и положительный перенос на Дубай",
        "#2563EB", out_st / "step1_v1_to_v2.png",
    )

    # Step 2: v2 -> v3 (+LoveDA Urban)
    plot_step_bar(
        "До: v2 Universal", "После: v3 Pro (+LoveDA Urban)",
        ["LoveDA Города\nTest mIoU", "LoveDA\nBuilding IoU", "LoveDA\nRoad IoU", "LandCover.ai\nTest mIoU", "Dubai Test\nmIoU (контроль)"],
        [sm["v2"]["loveda"]["mIoU"], sm["v2"]["loveda"]["Building"], sm["v2"]["loveda"]["Road"], sm["v2"]["landcover"]["mIoU"], sm["v2"]["dubai"]["mIoU"]],
        [sm["v3"]["loveda"]["mIoU"], sm["v3"]["loveda"]["Building"], sm["v3"]["loveda"]["Road"], sm["v3"]["landcover"]["mIoU"], sm["v3"]["dubai"]["mIoU"]],
        "Эффект Шага 2 (+LoveDA Urban): скачок на городских многоэтажках без потери Европы и Дубая",
        "#059669", out_st / "step2_v2_to_v3.png",
    )

    # Step 3: v3 -> v4 (+Massachusetts Roads)
    plot_step_bar(
        "До: v3 Pro", "После: v4 Road+ (+Mass. Roads)",
        ["Massachusetts\nRoad IoU", "LandCover.ai\nTest mIoU", "LandCover\nRoad IoU", "Dubai Test\nmIoU (контроль)", "LoveDA\nBuilding IoU"],
        [sm["v3"]["mass_road_iou"], sm["v3"]["landcover"]["mIoU"], sm["v3"]["landcover"]["Road"], sm["v3"]["dubai"]["mIoU"], sm["v3"]["loveda"]["Building"]],
        [sm["v4"]["mass_road_iou"], sm["v4"]["landcover"]["mIoU"], sm["v4"]["landcover"]["Road"], sm["v4"]["dubai"]["mIoU"], sm["v4"]["loveda"]["Building"]],
        "Эффект Шага 3 (+Massachusetts Roads): +15 п.п. на уличных сетях и рекорд на Европе (0,752)",
        "#0284C7", out_st / "step3_v3_to_v4.png",
    )

    # Step 4: v4 -> v5 (+DeepGlobe 0.5m & World Water)
    plot_step_bar(
        "До: v4 Road+", "После: v5 Omni (+DeepGlobe & Water)",
        ["Water Bodies\nОзёра/реки IoU", "DeepGlobe 0.5м\nWater IoU", "Massachusetts\nRoad IoU", "LandCover.ai\nTest mIoU", "Dubai Test\nmIoU (контроль)"],
        [sm["v4"]["wb_water_iou"], sm["v4"]["dg_water_iou"], sm["v4"]["mass_road_iou"], sm["v4"]["landcover"]["mIoU"], sm["v4"]["dubai"]["mIoU"]],
        [sm["v5"]["wb_water_iou"], sm["v5"]["dg_water_iou"], sm["v5"]["mass_road_iou"], sm["v5"]["landcover"]["mIoU"], sm["v5"]["dubai"]["mIoU"]],
        "Эффект Шага 4 (+DeepGlobe 0.5м & Water Bodies): почти двукратный рост на мировых водоёмах",
        "#0F766E", out_st / "step4_v4_to_v5.png",
    )

    # Full 5x6 heatmap
    plot_full_evolution_heatmap(sm, out_st / "step5_full_evolution_heatmap.png")
    print("Saved 5 dataset collages to", out_ds, "and 5 stage charts to", out_st)


if __name__ == "__main__":
    main()
