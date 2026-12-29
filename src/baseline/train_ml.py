"""Step 4 (Pipeline 2): Classical ML baselines (Dummy, LogReg, RF, LightGBM + 30 Optuna trials) & full-tile test inference."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.features import FEATURE_NAMES, extract_pixel_features, sample_stratified_pixels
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


def evaluate_full_tiles(
    pipeline: Pipeline,
    samples: List[Dict[str, Any]],
    rgb_to_idx: Dict[Tuple[int, int, int], int],
    class_names: List[str],
    num_classes: int,
    ignore_index: int,
    save_preds_dir: Path | None = None,
) -> Tuple[Dict[str, Any], np.ndarray, float]:
    """Predict full 2D masks on every tile image in `samples` and compute pixel-level segmentation metrics."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if save_preds_dir is not None:
        ensure_dir(save_preds_dir)

    latencies: List[float] = []
    for rec in samples:
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(rec["mask_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        target = encode_rgb_mask(mask_rgb, rgb_to_idx, ignore_index=ignore_index, nearest_fallback=False)

        t0 = time.perf_counter()
        feats_hw = extract_pixel_features(img_rgb)
        h, w, f = feats_hw.shape
        preds_flat = pipeline.predict(feats_hw.reshape(-1, f))
        pred_mask = preds_flat.reshape(h, w).astype(np.uint8)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        cm = update_confusion_matrix(cm, pred_mask, target, num_classes=num_classes, ignore_index=ignore_index)
        if save_preds_dir is not None:
            np.save(save_preds_dir / f"{rec['sample_id']}_pred.npy", pred_mask)

    metrics = metrics_from_confusion_matrix(cm, class_names)
    avg_latency_ms = float(np.mean(latencies)) if latencies else 0.0
    return metrics, cm, avg_latency_ms


def plot_optuna_diagnostics(study: optuna.Study, out_dir: Path) -> None:
    """Save Optuna optimization history and hyperparameter importance charts."""
    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    nums = [t.number for t in trials]
    vals = [t.value for t in trials]
    best_so_far = np.maximum.accumulate(vals)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(nums, vals, color="#2B6CB0", label="Trial Val mIoU", s=35)
    axes[0].plot(nums, best_so_far, color="#E53E3E", linewidth=2.0, label="Best Val mIoU")
    axes[0].set_xlabel("Optuna Trial")
    axes[0].set_ylabel("Validation mIoU")
    axes[0].set_title("LightGBM Optuna Optimization History (30 Trials)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    try:
        importances = optuna.importance.get_param_importances(study)
        p_names = list(importances.keys())[::-1]
        p_vals = [importances[k] for k in p_names]
        axes[1].barh(p_names, p_vals, color="#3182CE")
        axes[1].set_xlabel("Relative Importance")
        axes[1].set_title("Optuna Hyperparameter Importances")
        axes[1].grid(axis="x", alpha=0.3)
    except Exception:
        axes[1].text(0.5, 0.5, "Not enough completed trials for importance", ha="center")

    fig.tight_layout()
    fig.savefig(out_dir / "optuna_lightgbm_study.png", dpi=180)
    plt.close(fig)


def plot_feature_importances(rf_pipe: Pipeline, lgbm_pipe: Pipeline, out_dir: Path) -> Dict[str, Any]:
    """Plot and save Random Forest and LightGBM engineered pixel feature importances."""
    rf_imp = rf_pipe.named_steps["clf"].feature_importances_
    lgb_imp = lgbm_pipe.named_steps["clf"].feature_importances_.astype(np.float64)
    if lgb_imp.sum() > 0:
        lgb_imp = lgb_imp / lgb_imp.sum()

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    rf_order = np.argsort(rf_imp)
    axes[0].barh([FEATURE_NAMES[i] for i in rf_order], rf_imp[rf_order], color="#2F855A")
    axes[0].set_title("Random Forest Feature Importances (Gini)")
    axes[0].set_xlabel("Normalized Importance")
    axes[0].grid(axis="x", alpha=0.3)

    lgb_order = np.argsort(lgb_imp)
    axes[1].barh([FEATURE_NAMES[i] for i in lgb_order], lgb_imp[lgb_order], color="#6B46C1")
    axes[1].set_title("Tuned LightGBM Feature Importances (Normalized Splits)")
    axes[1].set_xlabel("Normalized Importance")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "ml_feature_importances.png", dpi=180)
    plt.close(fig)

    return {
        "random_forest": {FEATURE_NAMES[i]: round(float(rf_imp[i]), 5) for i in rf_order[::-1]},
        "lightgbm": {FEATURE_NAMES[i]: round(float(lgb_imp[i]), 5) for i in lgb_order[::-1]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on tiny pixel subset & 2 Optuna trials")
    parser.add_argument("--force", action="store_true", help="Re-train even if identical config already finished")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    with open(PROJECT_ROOT / cfg["data"]["split_file"], "r", encoding="utf-8") as f:
        split_data = json.load(f)

    class_names, rgb_to_idx, _ = get_class_definitions(cfg)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"]["ignore_index"])

    n_train_px = 2000 if args.smoke else int(cfg["ml"]["train_sample_pixels"])
    n_val_px = 2000 if args.smoke else int(cfg["ml"]["val_sample_pixels"])
    n_trials = 2 if args.smoke else int(cfg["ml"]["optuna_trials"])

    models_dir = ensure_dir(PROJECT_ROOT / ("checkpoints/smoke_ml" if args.smoke else cfg["ml"]["models_dir"]))
    fig_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["figures_dir"] / ("smoke_ml" if args.smoke else "ml"))
    summary_file = models_dir / "ml_results.json"

    run_spec = {
        "stage": "train_ml",
        "smoke": args.smoke,
        "seed": seed,
        "train_pixels": n_train_px,
        "val_pixels": n_val_px,
        "optuna_trials": n_trials,
        "features": FEATURE_NAMES,
    }
    r_hash = config_hash(run_spec)
    if summary_file.exists() and not args.force and not args.smoke:
        with open(summary_file, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("config_hash") == r_hash:
            print(f"[SKIP] Identical ML suite (hash={r_hash}) already completed in {summary_file}")
            return

    train_samples = split_data["samples"]["train"][:2] if args.smoke else split_data["samples"]["train"]
    val_samples = split_data["samples"]["val"][:1] if args.smoke else split_data["samples"]["val"]
    test_samples = split_data["samples"]["test"][:1] if args.smoke else split_data["samples"]["test"]

    print(f"Sampling {n_train_px:,} stratified train pixels and {n_val_px:,} val pixels (proportional priors)...")
    X_train, y_train = sample_stratified_pixels(
        train_samples, rgb_to_idx, num_classes, ignore_index, n_train_px, seed=seed, balanced=False
    )
    X_val, y_val = sample_stratified_pixels(
        val_samples, rgb_to_idx, num_classes, ignore_index, n_val_px, seed=seed + 1, balanced=False
    )
    print(f"  X_train={X_train.shape}, X_val={X_val.shape}")

    mlflow.set_tracking_uri(cfg["project"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["project"]["mlflow_experiment"])

    # --- Optuna 30 trials for LightGBM on validation ---
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    scaler_opt = StandardScaler().fit(X_train)
    X_train_sc = scaler_opt.transform(X_train)
    X_val_sc = scaler_opt.transform(X_val)

    print(f"Running Optuna ({n_trials} trials) for LightGBM on validation mIoU (all CPU cores)...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

    with mlflow.start_run(run_name="ML_LightGBM_Optuna_Search" + ("_SMOKE" if args.smoke else "")):
        mlflow.set_tags({"stage": "ml_optuna", "model_type": "LightGBM", "data_version": cfg["project"]["data_version"]})
        mlflow.log_params({"n_trials": n_trials, "train_pixels": len(y_train), "val_pixels": len(y_val)})

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50 if args.smoke else 120, 100 if args.smoke else 550),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 14),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
                "n_jobs": -1,
                "random_state": seed,
                "verbose": -1,
            }
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_train_sc, y_train)
            val_preds = clf.predict(X_val_sc)
            cm_val = update_confusion_matrix(
                np.zeros((num_classes, num_classes), dtype=np.int64),
                val_preds,
                y_val,
                num_classes=num_classes,
                ignore_index=ignore_index,
            )
            val_m = metrics_from_confusion_matrix(cm_val, class_names)
            score = val_m["mIoU"]

            with mlflow.start_run(run_name=f"optuna_trial_{trial.number:02d}", nested=True):
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics({"val_sample_mIoU": score, "val_sample_dice": val_m["macro_dice"]})
            return score

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_lgb_params = dict(study.best_params)
        best_lgb_params.update({"subsample_freq": 1, "n_jobs": -1, "random_state": seed, "verbose": -1})
        print(f"  Best Optuna Val sample mIoU: {study.best_value:.4f} | params={study.best_params}")

        if not args.smoke:
            plot_optuna_diagnostics(study, fig_dir)
            mlflow.log_artifact(str(fig_dir / "optuna_lightgbm_study.png"), artifact_path="optuna")
        mlflow.log_metric("best_val_sample_mIoU", study.best_value)

    # --- Train all 4 leak-free classical ML pipelines ---
    candidates = {
        "ml_dummy": (
            "Dummy (Most Frequent)",
            Pipeline([("scaler", StandardScaler()), ("clf", DummyClassifier(strategy="most_frequent"))]),
        ),
        "ml_logreg": (
            "Logistic Regression",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=150 if args.smoke else 500, random_state=seed))]),
        ),
        "ml_rf": (
            "Random Forest",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=40 if args.smoke else 250,
                            max_depth=18,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        ),
        "ml_lightgbm": (
            "LightGBM (Optuna)",
            Pipeline([("scaler", StandardScaler()), ("clf", lgb.LGBMClassifier(**best_lgb_params))]),
        ),
    }

    results_out: Dict[str, Any] = {
        "config_hash": r_hash,
        "feature_names": FEATURE_NAMES,
        "train_pixels": int(len(y_train)),
        "optuna_best_val_sample_mIoU": float(study.best_value),
        "optuna_best_params": {k: v for k, v in study.best_params.items()},
        "models": {},
    }

    trained_pipes: Dict[str, Pipeline] = {}
    for key, (display_name, pipe) in candidates.items():
        print(f"\nTraining {display_name} ...")
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time_s = time.perf_counter() - t0
        trained_pipes[key] = pipe

        model_path = models_dir / f"{key}.joblib"
        joblib.dump(pipe, model_path)

        # Evaluate on full validation tiles & full test tiles
        val_metrics, val_cm, _ = evaluate_full_tiles(
            pipe, val_samples, rgb_to_idx, class_names, num_classes, ignore_index, save_preds_dir=None
        )
        preds_dir = models_dir / "preds_test" / key
        test_metrics, test_cm, latency_ms = evaluate_full_tiles(
            pipe, test_samples, rgb_to_idx, class_names, num_classes, ignore_index, save_preds_dir=preds_dir
        )

        print(
            f"  {display_name:22s} | fit={fit_time_s:5.1f}s | Val mIoU={val_metrics['mIoU']:.4f} | "
            f"Test mIoU={test_metrics['mIoU']:.4f} | Test Dice={test_metrics['macro_dice']:.4f} | "
            f"Latency={latency_ms:.1f} ms/tile"
        )

        results_out["models"][key] = {
            "model_key": key,
            "display_name": display_name,
            "family": "ML",
            "fit_time_s": round(fit_time_s, 3),
            "epoch_time_s": round(fit_time_s, 3),
            "params_count": 0,
            "latency_ms_per_tile": round(latency_ms, 2),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "test_confusion_matrix": test_cm.tolist(),
            "preds_test_dir": str(preds_dir.relative_to(PROJECT_ROOT)),
        }

        with mlflow.start_run(run_name=f"{key}" + ("_SMOKE" if args.smoke else "")):
            mlflow.set_tags(
                {
                    "stage": "ml",
                    "model_type": display_name,
                    "data_version": cfg["project"]["data_version"],
                    "smoke": str(args.smoke),
                }
            )
            mlflow.log_param("num_features", len(FEATURE_NAMES))
            mlflow.log_param("train_pixels", len(y_train))
            mlflow.log_metrics(
                {
                    "fit_time_s": fit_time_s,
                    "val_mIoU": val_metrics["mIoU"],
                    "val_macro_dice": val_metrics["macro_dice"],
                    "test_mIoU": test_metrics["mIoU"],
                    "test_macro_dice": test_metrics["macro_dice"],
                    "test_pixel_accuracy": test_metrics["pixel_accuracy"],
                    "latency_ms_per_tile": latency_ms,
                }
            )

    if not args.smoke:
        feat_imp = plot_feature_importances(trained_pipes["ml_rf"], trained_pipes["ml_lightgbm"], fig_dir)
        results_out["feature_importances"] = feat_imp

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results_out, f, indent=2)
    print(f"\nSaved ML results to {summary_file}")


if __name__ == "__main__":
    main()
