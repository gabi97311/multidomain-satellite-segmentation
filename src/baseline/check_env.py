"""Verify OS, CPU, PyTorch CUDA on RTX 4050, MLflow SQLite, and required libraries."""
import os
import platform
import sys
import mlflow
import torch


def main() -> None:
    print("=== ENVIRONMENT CHECK ===")
    print(f"OS            : {platform.platform()}")
    print(f"Python        : {sys.version.split()[0]} ({sys.executable})")
    print(f"CPU cores     : {os.cpu_count()}")
    print(f"PyTorch       : {torch.__version__}")
    print(f"Torch CUDA    : {torch.version.cuda}")
    print(f"cuDNN         : {torch.backends.cudnn.version()}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available in PyTorch!")

    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"GPU 0         : {device_name} ({vram_gb:.2f} GB VRAM)")

    # Quick FP16 AMP tensor op on GPU
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    x = torch.randn(2, 3, 512, 512, device="cuda")
    conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).cuda()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y = conv(x)
    torch.cuda.synchronize()
    print(f"AMP 512x512 test: OK (output shape={tuple(y.shape)}, dtype={y.dtype})")

    # Verify required libraries import cleanly
    for mod in [
        "torchvision",
        "segmentation_models_pytorch",
        "albumentations",
        "cv2",
        "sklearn",
        "lightgbm",
        "optuna",
        "mlflow",
        "kagglehub",
    ]:
        m = __import__(mod)
        ver = getattr(m, "__version__", "OK")
        print(f"  [OK] {mod}: {ver}")

    # Verify MLflow SQLite tracking URI
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dubai_aerial_segmentation")
    print("MLflow SQLite : OK (sqlite:///mlflow.db)")


if __name__ == "__main__":
    main()
