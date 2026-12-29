"""Pre-cache ImageNet ResNet-34 encoder weights inside cache/torch_home for offline GPU training."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.models import build_model


def main() -> None:
    print("Ensuring ResNet-34 ImageNet pretrained weights are cached locally...")
    m = build_model("resnet34_unet", num_classes=5)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"ResNet-34 U-Net ready! Total parameters: {n_params:,}")


if __name__ == "__main__":
    main()
