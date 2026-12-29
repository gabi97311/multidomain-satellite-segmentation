"""
Sequential, fault-tolerant, resumable orchestrator for the entire Dubai MBRSC segmentation project.
- Runs jobs one by one in subprocesses
- Continues after a failure and logs errors to logs/run_all.log
- Resumes cleanly from logs/run_state.json (and SHA-256 checkpoint registry)
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.core.utils import PROJECT_ROOT, ensure_dir, load_config


def set_windows_keep_awake(enable: bool) -> None:
    """Prevent Windows idle sleep while training runs (screen may still turn off); restores on exit."""
    if os.name != "nt":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def build_jobs(smoke: bool = False) -> List[Tuple[str, List[str], bool]]:
    """
    Return ordered list of (job_name, command_args, always_rerun).
    Ablations run before 50-epoch ResNet-34 U-Net so the validation-winning hyperparameters
    are selected automatically without touching Test.
    """
    py = sys.executable
    if smoke:
        return [
            ("smoke_ml", [py, "src/baseline/train_ml.py", "--smoke"], False),
            ("smoke_ablations", [py, "src/baseline/ablations.py", "--smoke"], False),
            ("smoke_dl_pixel_mlp", [py, "src/baseline/train_dl.py", "--arch", "pixel_mlp", "--smoke"], False),
            ("smoke_dl_custom_unet", [py, "src/baseline/train_dl.py", "--arch", "custom_unet", "--smoke"], False),
            ("smoke_dl_se_unet", [py, "src/baseline/train_dl.py", "--arch", "se_unet", "--smoke"], False),
            ("smoke_dl_resnet34_unet", [py, "src/baseline/train_dl.py", "--arch", "resnet34_unet", "--smoke"], False),
            ("smoke_evaluate", [py, "src/baseline/evaluate.py", "--smoke"], True),
        ]

    return [
        ("01_download_and_audit", [py, "src/baseline/download_and_audit.py"], False),
        ("02_split_and_cache", [py, "src/baseline/split_and_cache.py"], False),
        ("03_eda", [py, "src/baseline/eda.py"], False),
        ("04_train_ml", [py, "src/baseline/train_ml.py"], False),
        ("05_ablations_resnet34", [py, "src/baseline/ablations.py"], False),
        ("06_dl_pixel_mlp", [py, "src/baseline/train_dl.py", "--arch", "pixel_mlp"], False),
        ("07_dl_custom_unet", [py, "src/baseline/train_dl.py", "--arch", "custom_unet"], False),
        ("08_dl_se_unet", [py, "src/baseline/train_dl.py", "--arch", "se_unet"], False),
        ("09_dl_resnet34_unet", [py, "src/baseline/train_dl.py", "--arch", "resnet34_unet"], False),
        ("10_evaluate", [py, "src/baseline/evaluate.py"], True),
    ]


def precheck_artifact_done(job_name: str, cfg: Dict[str, Any]) -> bool:
    """Allow seamless resume if earlier setup steps were already run manually before run_all.py."""
    if job_name == "01_download_and_audit":
        return (PROJECT_ROOT / cfg["data"]["data_info_file"]).exists()
    if job_name == "02_split_and_cache":
        return (PROJECT_ROOT / cfg["data"]["split_file"]).exists() and (
            PROJECT_ROOT / cfg["data"]["stats_file"]
        ).exists()
    if job_name == "03_eda":
        return (PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "eda" / "eda_summary.json").exists()
    if job_name == "04_train_ml":
        return (PROJECT_ROOT / cfg["ml"]["models_dir"] / "ml_results.json").exists()
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke test of the entire pipeline")
    parser.add_argument("--force", action="store_true", help="Ignore resume state and rerun all jobs")
    args = parser.parse_args()

    cfg = load_config()
    logs_dir = ensure_dir(PROJECT_ROOT / cfg["outputs"]["logs_dir"])
    state_path = logs_dir / ("smoke_state.json" if args.smoke else "run_state.json")
    log_path = logs_dir / ("smoke_run_all.log" if args.smoke else "run_all.log")

    state: Dict[str, Any] = {"completed": {}, "failed": {}}
    if state_path.exists() and not args.force and not args.smoke:
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)

    def log_msg(msg: str) -> None:
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    jobs = build_jobs(smoke=args.smoke)
    log_msg(f"=== STARTING {'SMOKE' if args.smoke else 'FULL'} PIPELINE ({len(jobs)} jobs) ===")

    set_windows_keep_awake(True)
    failures: List[str] = []
    t_pipeline0 = time.perf_counter()

    try:
        for job_name, cmd, always_rerun in jobs:
            if not always_rerun and not args.force and not args.smoke:
                if job_name in state["completed"] or precheck_artifact_done(job_name, cfg):
                    log_msg(f"[RESUME SKIP] Job '{job_name}' already completed.")
                    state["completed"].setdefault(job_name, {"status": "preexisting"})
                    with open(state_path, "w", encoding="utf-8") as sf:
                        json.dump(state, sf, indent=2)
                    continue

            log_msg(f"--- RUNNING JOB: {job_name} | cmd={' '.join(cmd)} ---")
            job_log_path = logs_dir / f"{job_name}.log"
            t0 = time.perf_counter()

            try:
                with open(job_log_path, "w", encoding="utf-8") as jf:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(PROJECT_ROOT),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        jf.write(line)
                        jf.flush()
                    ret = proc.wait()

                elapsed = time.perf_counter() - t0
                if ret == 0:
                    log_msg(f"[OK] Job '{job_name}' finished in {elapsed:.1f}s.")
                    state["completed"][job_name] = {
                        "duration_s": round(elapsed, 2),
                        "finished_at": dt.datetime.now().isoformat(),
                    }
                    state["failed"].pop(job_name, None)
                else:
                    err_msg = f"Exited with return code {ret} (see {job_log_path})"
                    log_msg(f"[ERROR] Job '{job_name}' FAILED after {elapsed:.1f}s: {err_msg}")
                    failures.append(job_name)
                    state["failed"][job_name] = {
                        "return_code": ret,
                        "duration_s": round(elapsed, 2),
                        "log_file": str(job_log_path),
                        "failed_at": dt.datetime.now().isoformat(),
                    }
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                log_msg(f"[EXCEPTION] Job '{job_name}' crashed after {elapsed:.1f}s: {exc}")
                failures.append(job_name)
                state["failed"][job_name] = {
                    "exception": str(exc),
                    "duration_s": round(elapsed, 2),
                    "failed_at": dt.datetime.now().isoformat(),
                }

            with open(state_path, "w", encoding="utf-8") as sf:
                json.dump(state, sf, indent=2)
    finally:
        set_windows_keep_awake(False)

    total_s = time.perf_counter() - t_pipeline0
    if failures:
        log_msg(f"=== PIPELINE FINISHED IN {total_s:.1f}s WITH {len(failures)} FAILED JOB(S): {failures} ===")
        sys.exit(1)
    else:
        log_msg(f"=== ALL {len(jobs)} JOBS SUCCEEDED IN {total_s:.1f}s ===")


if __name__ == "__main__":
    main()
