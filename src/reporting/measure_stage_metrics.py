"""
Measure ALL 5 model versions (v1 Dubai, v2 Universal, v3 Pro, v4 Road+, v5 Omni) on the SAME 6 untouched test benchmarks,
so every improvement step can be shown with comparable numbers:
  Dubai Test (tiles), LandCover.ai Test, LoveDA Urban Test, Massachusetts Roads Test (Road IoU),
  DeepGlobe 0.5m Water Test (Water IoU), Global Water Bodies Test (Water IoU).
All models are evaluated in plain mode (no TTA, no macro water gate) for a fair like-for-like comparison.
Output: figures/presentation/stage_metrics.json
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.core.datasets import CachedPatchDataset
from src.core.losses import build_loss
from src.core.models import build_model
from src.finetune.refine_omni_waves import load_dir_records
from src.baseline.train_dl import evaluate_test_tiles_dl, validate_epoch
from src.finetune.train_omni import evaluate_partial_binary
from src.core.utils import PROJECT_ROOT, ensure_dir, get_class_definitions, load_config

cfg = load_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names, rgb_to_idx, _ = get_class_definitions(cfg)
split = json.load(open(PROJECT_ROOT / cfg["data"]["split_file"], encoding="utf-8"))
stats = json.load(open(PROJECT_ROOT / cfg["data"]["stats_file"], encoding="utf-8"))
lc = json.load(open(PROJECT_ROOT / "cache/landcover_split.json", encoding="utf-8"))
lv = json.load(open(PROJECT_ROOT / "cache/loveda_split.json", encoding="utf-8"))
rp = json.load(open(PROJECT_ROOT / "cache/roadplus_split.json", encoding="utf-8"))
om = json.load(open(PROJECT_ROOT / "cache/omni_water_split.json", encoding="utf-8"))
wb_test = load_dir_records(PROJECT_ROOT / "cache/world_water_patches_512/test", "world_water")

m_, s_ = stats["imagenet_rgb_mean"], stats["imagenet_rgb_std"]


def loader(recs):
    return DataLoader(CachedPatchDataset(recs, mean=m_, std=s_), batch_size=6, shuffle=False)


lc_l, lv_l = loader(lc["cached_patches"]["test"]), loader(lv["cached_patches"]["test"])
mass_l, dg_l, wb_l = loader(rp["mass_roads"]["test"]), loader(om["deepglobe_water"]["test"]), loader(wb_test)
crit = build_loss("ce_dice", num_classes=5, ignore_index=255, device=str(device))

reg = json.load(open(PROJECT_ROOT / "checkpoints/run_registry.json", encoding="utf-8"))
ck = PROJECT_ROOT / "checkpoints/dl"
paths = {
    "v1": PROJECT_ROOT / reg["runs_by_hash"][reg["aliases"]["dl_resnet34_unet"]]["checkpoint_path"],
    "v2": PROJECT_ROOT / json.load(open(ck / "universal_results.json", encoding="utf-8"))["checkpoint_path"],
    "v3": PROJECT_ROOT / json.load(open(ck / "pro_results.json", encoding="utf-8"))["checkpoint_path"],
    "v4": PROJECT_ROOT / json.load(open(ck / "roadplus_results.json", encoding="utf-8"))["checkpoint_path"],
    "v5": PROJECT_ROOT / json.load(open(ck / "omni_results.json", encoding="utf-8"))["checkpoint_path"],
}


def dom(m):
    d = {"mIoU": float(m["mIoU"])}
    for c in class_names:
        d[c] = float(m[f"iou_{c}"])
    return d


out = {}
for tag, p in paths.items():
    model = build_model("resnet34_unet", num_classes=5).to(device)
    model.load_state_dict(torch.load(p, map_location=device, weights_only=True)["model_state_dict"])
    model.eval()
    dm, _, _ = evaluate_test_tiles_dl(model, split["samples"]["test"], stats, True, 512, rgb_to_idx, class_names, 5, 255, device, True, None)
    _, lcm, _ = validate_epoch(model, lc_l, crit, device, 5, 255, class_names, True)
    _, lvm, _ = validate_epoch(model, lv_l, crit, device, 5, 255, class_names, True)
    out[tag] = {
        "dubai": dom(dm), "landcover": dom(lcm), "loveda": dom(lvm),
        "mass_road_iou": evaluate_partial_binary(model, mass_l, device, 2, 10, 11)["iou"],
        "dg_water_iou": evaluate_partial_binary(model, dg_l, device, 4, 20, 21)["iou"],
        "wb_water_iou": evaluate_partial_binary(model, wb_l, device, 4, 20, 21)["iou"],
    }
    r = out[tag]
    print(f"{tag}: Dubai={r['dubai']['mIoU']:.4f} LC={r['landcover']['mIoU']:.4f} LoveDA={r['loveda']['mIoU']:.4f} "
          f"MassRoad={r['mass_road_iou']:.4f} DGWater={r['dg_water_iou']:.4f} WBWater={r['wb_water_iou']:.4f}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

dst = ensure_dir(PROJECT_ROOT / "figures/presentation") / "stage_metrics.json"
dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Saved", dst)
