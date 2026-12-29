"""Step 3 (Pipeline 1): Exploratory Data Analysis (EDA) and data quality / leakage audit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import seaborn as sns
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.features import FEATURE_NAMES, sample_stratified_pixels
from src.core.utils import (
    PROJECT_ROOT,
    decode_mask_to_rgb,
    encode_rgb_mask,
    ensure_dir,
    get_class_definitions,
    load_config,
    set_seed,
)


def compute_dhash(img_rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference perceptual hash (dHash) for near-duplicate checking."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_dist(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def plot_class_balance(
    split_data: Dict[str, Any],
    data_info: Dict[str, Any],
    class_names: List[str],
    class_colors_hex: List[str],
    out_dir: Path,
) -> None:
    """Plot grouped class share bars, log-scale pixel counts, and per-tile class share heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    splits = ["train", "val", "test"]
    x = np.arange(len(class_names))
    width = 0.25

    for idx, s in enumerate(splits):
        cp = split_data["class_pixels_per_split"][s]
        tot = max(sum(cp.values()), 1)
        pcts = [100.0 * cp[c] / tot for c in class_names]
        counts = [cp[c] for c in class_names]
        axes[0].bar(x + (idx - 1) * width, pcts, width=width, label=s.upper())
        axes[1].bar(x + (idx - 1) * width, counts, width=width, label=s.upper())

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=20)
    axes[0].set_ylabel("Share of Valid Pixels (%)")
    axes[0].set_title("Class Share per Split (%)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names, rotation=20)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Pixel Count (log scale)")
    axes[1].set_title("Absolute Class Pixel Counts (Log Scale)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    # Per-parent-tile heatmap
    tiles = sorted(data_info["parent_tiles"])
    heat = np.zeros((len(tiles), len(class_names)), dtype=np.float64)
    tile_labels = []
    tile_to_split = {}
    for s, tl in split_data["parent_tiles"].items():
        for t in tl:
            tile_to_split[t] = s.upper()
    for r_i, t in enumerate(tiles):
        cp = data_info["per_tile_summary"][t]["class_pixels"]
        tot = max(sum(cp[c] for c in class_names), 1)
        for c_i, c in enumerate(class_names):
            heat[r_i, c_i] = 100.0 * cp[c] / tot
        tile_labels.append(f"{t} ({tile_to_split[t]})")

    sns.heatmap(
        heat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=tile_labels,
        ax=axes[2],
        cbar_kws={"label": "% pixels"},
    )
    axes[2].set_title("Class Distribution Across Parent Tiles (%)")

    fig.tight_layout()
    fig.savefig(out_dir / "01_class_balance_per_split.png", dpi=180)
    plt.close(fig)


def plot_color_histograms_and_kde(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_names: List[str],
    class_colors_hex: List[str],
    out_dir: Path,
) -> None:
    """Plot RGB, HSV, and CIE-LAB step histograms + Gaussian KDE curves per class."""
    channels = ["R", "G", "B", "H", "S", "V", "L", "A_lab", "B_lab"]
    titles = [
        "Red (RGB)", "Green (RGB)", "Blue (RGB)",
        "Hue (HSV)", "Saturation (HSV)", "Value / Brightness (HSV)",
        "Lightness L* (LAB)", "Green-Red a* (LAB)", "Blue-Yellow b* (LAB)",
    ]
    ch_indices = [FEATURE_NAMES.index(ch) for ch in channels]

    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    grid_x = np.linspace(0.0, 1.0, 160)
    rng = np.random.default_rng(42)

    for ax, feat_idx, title in zip(axes.flatten(), ch_indices, titles):
        for c_i, (cname, chex) in enumerate(zip(class_names, class_colors_hex)):
            vals = X_train[y_train == c_i, feat_idx]
            if vals.size == 0:
                continue
            if vals.size > 3000:
                vals_kde = rng.choice(vals, size=3000, replace=False)
            else:
                vals_kde = vals
            ax.hist(vals, bins=40, range=(0, 1), density=True, histtype="step", alpha=0.45, color=chex, linewidth=1.0)
            if np.std(vals_kde) > 1e-5:
                kde = gaussian_kde(vals_kde, bw_method=0.15)
                ax.plot(grid_x, kde(grid_x), color=chex, linewidth=2.0, label=cname)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.25)

    axes[0, 0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Per-Class RGB / HSV / CIE-LAB Histograms & KDE Curves (Train Split)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "02_rgb_hsv_lab_hist_kde.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pca_2d(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_names: List[str],
    class_colors_hex: List[str],
    out_dir: Path,
) -> Dict[str, Any]:
    """Fit StandardScaler + 2D PCA strictly on Train pixels and plot scatter + top loadings."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_

    rng = np.random.default_rng(42)
    plot_idx = rng.choice(len(y_train), size=min(8000, len(y_train)), replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for c_i, (cname, chex) in enumerate(zip(class_names, class_colors_hex)):
        m = y_train[plot_idx] == c_i
        axes[0].scatter(
            coords[plot_idx][m, 0],
            coords[plot_idx][m, 1],
            s=8,
            alpha=0.45,
            color=chex,
            label=cname,
        )
    axes[0].set_xlabel(f"PC1 ({100*evr[0]:.1f}% variance)")
    axes[0].set_ylabel(f"PC2 ({100*evr[1]:.1f}% variance)")
    axes[0].set_title("2D PCA of 27 Pixel Features (Train-Only StandardScaler)")
    axes[0].legend(markerscale=2.5)
    axes[0].grid(alpha=0.3)

    # Top feature loadings bar plot
    loading_mag = np.hypot(pca.components_[0], pca.components_[1])
    top_k = np.argsort(loading_mag)[-12:]
    y_pos = np.arange(len(top_k))
    axes[1].barh(y_pos - 0.18, pca.components_[0, top_k], height=0.35, label="PC1 loading")
    axes[1].barh(y_pos + 0.18, pca.components_[1, top_k], height=0.35, label="PC2 loading")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([FEATURE_NAMES[i] for i in top_k])
    axes[1].set_xlabel("Loading Weight")
    axes[1].set_title("Top-12 Engineered Feature Loadings on PC1 & PC2")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "03_pca_2d_projection.png", dpi=180)
    plt.close(fig)

    return {
        "explained_variance_ratio": [round(float(x), 5) for x in evr],
        "cumulative_2d_variance": round(float(evr.sum()), 5),
        "top_features_by_loading": [FEATURE_NAMES[i] for i in top_k[::-1]],
    }


def analyze_connected_components(
    all_samples: List[Dict[str, Any]],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    class_names: List[str],
    class_colors_hex: List[str],
    ignore_index: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Measure connected-component counts and log1p(area) distributions per class."""
    areas_by_class: Dict[str, List[int]] = {c: [] for c in class_names}

    for rec in all_samples:
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        m_idx = encode_rgb_mask(mask_rgb, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)
        for c_i, cname in enumerate(class_names):
            binary = (m_idx == c_i).astype(np.uint8)
            if not np.any(binary):
                continue
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for lbl in range(1, num_labels):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area > 0:
                    areas_by_class[cname].append(area)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    log_data = [np.log1p(areas_by_class[c]) for c in class_names]
    bp = axes[0].boxplot(log_data, tick_labels=class_names, patch_artist=True, showfliers=False)
    for patch, chex in zip(bp["boxes"], class_colors_hex):
        patch.set_facecolor(chex)
        patch.set_alpha(0.75)
    axes[0].set_ylabel("log(1 + Component Area in Pixels)")
    axes[0].set_title("Connected-Component Area Distribution per Class")
    axes[0].grid(axis="y", alpha=0.3)

    counts = [len(areas_by_class[c]) for c in class_names]
    axes[1].bar(class_names, counts, color=class_colors_hex, alpha=0.85)
    axes[1].set_ylabel("Number of Connected Components")
    axes[1].set_title("Total Connected Components Across 72 Images")
    for i, cnt in enumerate(counts):
        axes[1].text(i, cnt + max(counts) * 0.015, str(cnt), ha="center", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "04_connected_components_areas.png", dpi=180)
    plt.close(fig)

    summary = {}
    for c in class_names:
        arr = np.array(areas_by_class[c], dtype=np.float64)
        summary[c] = {
            "num_components": int(arr.size),
            "median_area_px": round(float(np.median(arr)), 1) if arr.size else 0.0,
            "mean_area_px": round(float(np.mean(arr)), 1) if arr.size else 0.0,
            "p90_area_px": round(float(np.percentile(arr, 90)), 1) if arr.size else 0.0,
        }
    return summary


def run_duplicate_and_leakage_audit(
    samples_by_split: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
) -> Dict[str, Any]:
    """Check MD5 exact file duplicates and 64-bit perceptual dHash near-duplicates across splits."""
    items = []
    md5_map: Dict[str, List[str]] = {}

    for s_name, recs in samples_by_split.items():
        for rec in recs:
            raw_bytes = Path(rec["image_path"]).read_bytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()
            md5_map.setdefault(md5, []).append(f"{s_name}:{rec['sample_id']}")

            img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            dh = compute_dhash(img_rgb)
            brightness = float(img_rgb.mean())
            items.append(
                {
                    "split": s_name,
                    "sample_id": rec["sample_id"],
                    "md5": md5,
                    "dhash": dh,
                    "brightness": brightness,
                }
            )

    exact_dups = {k: v for k, v in md5_map.items() if len(v) > 1}
    near_dups = []
    cross_split_min_dists = []

    for i in range(len(items)):
        min_cross = 64
        for j in range(len(items)):
            if i == j:
                continue
            d = hamming_dist(items[i]["dhash"], items[j]["dhash"])
            if j > i and d <= 5:
                near_dups.append(
                    {
                        "a": f"{items[i]['split']}:{items[i]['sample_id']}",
                        "b": f"{items[j]['split']}:{items[j]['sample_id']}",
                        "hamming_distance": d,
                        "cross_split": items[i]["split"] != items[j]["split"],
                    }
                )
            if items[i]["split"] != items[j]["split"]:
                min_cross = min(min_cross, d)
        cross_split_min_dists.append(min_cross)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(cross_split_min_dists, bins=range(0, 36, 2), color="#2B6CB0", edgecolor="white", alpha=0.85)
    axes[0].axvline(5, color="red", linestyle="--", label="Near-duplicate threshold (<=5 bits)")
    axes[0].set_xlabel("Minimum Cross-Split Perceptual dHash Hamming Distance (bits)")
    axes[0].set_ylabel("Image Count")
    axes[0].set_title("Cross-Split Perceptual Hash Separation (Leakage Check)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for s_name, color in [("train", "#2B6CB0"), ("val", "#DD6B20"), ("test", "#38A169")]:
        b_vals = [it["brightness"] for it in items if it["split"] == s_name]
        axes[1].hist(b_vals, bins=15, alpha=0.6, label=s_name.upper(), color=color)
    axes[1].set_xlabel("Mean RGB Brightness (0-255)")
    axes[1].set_ylabel("Image Count")
    axes[1].set_title("Per-Image Brightness Distribution Across Splits")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "05_duplicate_and_quality_check.png", dpi=180)
    plt.close(fig)

    return {
        "total_images_checked": len(items),
        "exact_md5_duplicates_count": len(exact_dups),
        "exact_md5_duplicates": exact_dups,
        "perceptual_near_duplicates_le5_bits": near_dups,
        "min_cross_split_hamming_bits": int(min(cross_split_min_dists)),
    }


def plot_mask_overlays(
    samples_by_split: Dict[str, List[Dict[str, Any]]],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    idx_to_rgb: Dict[int, Tuple[int, int, int]],
    class_names: List[str],
    class_colors_hex: List[str],
    ignore_index: int,
    out_dir: Path,
) -> None:
    """Create a 3-row (Train / Val / Test) visual gallery of Image, Ground-Truth Mask, and 50% Overlay."""
    chosen: List[Tuple[str, Dict[str, Any]]] = []
    for s_name in ("train", "val", "test"):
        recs = samples_by_split[s_name]
        chosen.append((s_name.upper(), recs[0]))
        chosen.append((s_name.upper(), recs[len(recs) // 2]))

    fig, axes = plt.subplots(len(chosen), 3, figsize=(13, 3.3 * len(chosen)))
    for row_i, (s_label, rec) in enumerate(chosen):
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb_raw = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        m_idx = encode_rgb_mask(mask_rgb_raw, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)
        clean_mask_rgb = decode_mask_to_rgb(m_idx, idx_to_rgb)
        overlay = cv2.addWeighted(img_rgb, 0.55, clean_mask_rgb, 0.45, 0)

        axes[row_i, 0].imshow(img_rgb)
        axes[row_i, 0].set_title(f"[{s_label}] {rec['sample_id']} ({rec['width']}x{rec['height']})", fontsize=10)
        axes[row_i, 1].imshow(clean_mask_rgb)
        axes[row_i, 1].set_title("Ground-Truth Semantic Mask", fontsize=10)
        axes[row_i, 2].imshow(overlay)
        axes[row_i, 2].set_title("RGB + Mask Overlay", fontsize=10)
        for col_i in range(3):
            axes[row_i, col_i].axis("off")

    patches = [mpatches.Patch(color=chex, label=cname) for cname, chex in zip(class_names, class_colors_hex)]
    patches.append(mpatches.Patch(color="#9B9B9B", label="Unlabeled / Ignored"))
    fig.legend(handles=patches, loc="upper center", ncol=6, fontsize=10, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    fig.savefig(out_dir / "06_mask_overlays.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        split_data = json.load(f)
    with open(PROJECT_ROOT / cfg["data"]["data_info_file"], "r", encoding="utf-8") as f:
        data_info = json.load(f)

    class_names, rgb_to_idx, idx_to_rgb = get_class_definitions(cfg)
    classes_cfg = cfg["data"]["classes"]
    class_colors_hex = [
        (classes_cfg[i] if i in classes_cfg else classes_cfg[str(i)])["hex"]
        for i in range(len(class_names))
    ]
    ignore_index = int(cfg["data"]["ignore_index"])
    num_classes = int(cfg["data"]["num_classes"])

    out_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "eda")
    print(f"Running EDA and saving figures to {out_dir} ...")

    # 1. Class balance per split
    plot_class_balance(split_data, data_info, class_names, class_colors_hex, out_dir)
    print("  [1/6] Saved 01_class_balance_per_split.png")

    # Sample stratified train pixels once for Histograms/KDE and 2D PCA (strictly train-only!)
    X_eda, y_eda = sample_stratified_pixels(
        samples=split_data["samples"]["train"],
        rgb_to_idx=rgb_to_idx,
        num_classes=num_classes,
        ignore_index=ignore_index,
        total_pixels=30000,
        seed=int(cfg["project"]["seed"]),
    )

    # 2. RGB / HSV / LAB histograms + KDE
    plot_color_histograms_and_kde(X_eda, y_eda, class_names, class_colors_hex, out_dir)
    print("  [2/6] Saved 02_rgb_hsv_lab_hist_kde.png")

    # 3. 2D PCA
    pca_info = plot_pca_2d(X_eda, y_eda, class_names, class_colors_hex, out_dir)
    print(f"  [3/6] Saved 03_pca_2d_projection.png (2D var={100*pca_info['cumulative_2d_variance']:.1f}%)")

    # 4. Connected-component areas
    all_samples = (
        split_data["samples"]["train"]
        + split_data["samples"]["val"]
        + split_data["samples"]["test"]
    )
    cc_info = analyze_connected_components(
        all_samples, rgb_to_idx, class_names, class_colors_hex, ignore_index, out_dir
    )
    print("  [4/6] Saved 04_connected_components_areas.png")

    # 5. Duplicate & cross-split leakage check
    dup_info = run_duplicate_and_leakage_audit(split_data["samples"], out_dir)
    print(
        f"  [5/6] Saved 05_duplicate_and_quality_check.png "
        f"(exact_dups={dup_info['exact_md5_duplicates_count']}, "
        f"near_dups={len(dup_info['perceptual_near_duplicates_le5_bits'])}, "
        f"min_cross_split_dhash={dup_info['min_cross_split_hamming_bits']} bits)"
    )

    # 6. Mask overlays
    plot_mask_overlays(
        split_data["samples"], rgb_to_idx, idx_to_rgb, class_names, class_colors_hex, ignore_index, out_dir
    )
    print("  [6/6] Saved 06_mask_overlays.png")

    eda_summary = {
        "pca": pca_info,
        "connected_components": cc_info,
        "duplicates_audit": dup_info,
    }
    summary_path = out_dir / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # Log EDA run & artifacts to MLflow
    mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["project"]["mlflow_experiment"])
    with mlflow.start_run(run_name="01_EDA_and_Audit"):
        mlflow.set_tags({"stage": "eda", "data_version": cfg["project"]["data_version"]})
        mlflow.log_metrics(
            {
                "pca_2d_explained_var": pca_info["cumulative_2d_variance"],
                "exact_md5_duplicates": dup_info["exact_md5_duplicates_count"],
                "near_duplicates_count": len(dup_info["perceptual_near_duplicates_le5_bits"]),
                "min_cross_split_hamming": dup_info["min_cross_split_hamming_bits"],
            }
        )
        mlflow.log_artifacts(str(out_dir), artifact_path="eda")
    print("Logged EDA artifacts and metrics to MLflow.")


if __name__ == "__main__":
    main()
