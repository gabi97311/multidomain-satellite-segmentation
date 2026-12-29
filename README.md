# Multi-Class Semantic Segmentation of Aerial & Satellite Imagery

End-to-end Machine Learning & Deep Learning pipeline for 5-class semantic segmentation of aerial and satellite imagery (**Building**, **Land**, **Road**, **Vegetation**, **Water**; *Unlabeled* ignored), built on **Dubai MBRSC** and progressively generalized across **6 geographic domains** up to **U-Net (ResNet-34) Omni (`v5`)**.

Includes an interactive **FastAPI + React (Vite + Tailwind)** web application for live satellite image inference, side-by-side multi-model comparison, benchmark & ablation analytics, and XAI figure exploration.

![Evolution v1 to v5 Heatmap](figures/presentation/stages/step5_full_evolution_heatmap.png)

---

## Pretrained Weights (Google Drive — No Retraining Needed)

All 13 trained model weights (`checkpoints/`, 537 MB zipped) are hosted externally to keep the Git repository lightweight:

> **Download link:** [Pretrained Model Checkpoints — All 13 Models (Google Drive)](https://drive.google.com/file/d/1meIxQclNXg5U4s1azdax003SbZYpnnVr/view?usp=sharing)

### How to install weights
1. Download the archive from the Google Drive link above.
2. Extract it into the project root so the structure matches:
   ```text
   checkpoints/
   ├── dl/
   │   ├── dl_resnet34_unet_omni_best.pt          # v5 Omni (best 5-domain model)
   │   ├── dl_resnet34_unet_roadplus_best.pt      # v4 Road+
   │   ├── dl_resnet34_unet_pro_best.pt           # v3 Pro (+LoveDA Urban)
   │   ├── dl_resnet34_unet_universal_best.pt     # v2 Universal (+LandCover.ai)
   │   ├── dl_resnet34_unet_09c9596bb78f_best.pt  # v1 Baseline (Dubai)
   │   ├── dl_se_unet_2d78ef202a3b_best.pt        # SE-UNet
   │   ├── dl_custom_unet_19426f92cfe6_best.pt    # Custom U-Net
   │   └── dl_pixel_mlp_2e0e787b7fe5_best.pt      # Pixel MLP
   └── ml/
       ├── ml_lightgbm.joblib                     # LightGBM (Optuna 30 trials)
       ├── ml_rf.joblib                           # Random Forest
       ├── ml_logreg.joblib                       # Logistic Regression
       └── ml_dummy.joblib                        # Dummy Classifier
   ```
3. Launch `python app.py` — all models will be detected automatically in the UI.

---

## Key Results: Evolution `v1 → v5` Across 6 Independent Test Sets

All 5 generations of `U-Net (ResNet-34)` evaluated under an identical plain-inference protocol (no TTA):

| Version | Added Dataset | Dubai mIoU | LandCover mIoU | LoveDA Urban | MassRoads IoU | DeepGlobe Water | Water Bodies | Avg (6 Tests) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 Baseline** | Dubai MBRSC | 0.5668 | 0.2012 | 0.1518 | 0.2704 | 0.2274 | 0.3008 | **0.2864** |
| **v2 Universal** | + LandCover.ai | 0.5748 | **0.7147** | 0.3656 | 0.3316 | 0.5957 | 0.3234 | **0.4843** |
| **v3 Pro** | + LoveDA Urban | 0.5808 | 0.7294 | **0.6521** | 0.3439 | 0.5952 | 0.2964 | **0.5330** |
| **v4 Road+** | + Massachusetts Roads | 0.5801 | 0.7515 | 0.6391 | **0.4938** | 0.6118 | 0.3165 | **0.5655** |
| **v5 Omni** | + DeepGlobe & Global Water | 0.5652* | 0.7407 | 0.6341 | 0.4880 | **0.6994** | **0.5850** | **0.6187** |

*\*With validation-calibrated macro-water gate in `app.py`: Dubai Test mIoU = **0.5719**, Water IoU = **0.9534**.*

### Highlights
- **ML vs DL (Dubai Test):** `LightGBM (Optuna)` 0.4408 mIoU (8 773 ms/tile) → `U-Net (ResNet-34)` 0.5668–0.5808 mIoU (**98.6 ms/tile** on RTX 4050 — **89× faster**).
- **One-Factor Ablation Winners (20 epochs, Val mIoU):** `CE + Dice` loss, `AdamW`, `LR = 3e-4`, `CosineAnnealingLR`.
- **Leakage-Free Protocol:** Split strictly by parent tile (`split.json`), zero duplicates verified by dHash, all hyperparameters & thresholds tuned on validation only.

![Real-World Before vs After](figures/presentation/04_visual_before_after_realworld.png)

---

## Project Structure

```text
├── app.py                   # FastAPI inference & analytics backend
├── config.yaml              # Shared pipeline hyperparameters & paths
├── run_all.py               # Resumable end-to-end training orchestrator
├── split.json               # Leakage-free parent-tile Train/Val/Test split
├── results.csv              # 28 logged benchmark & ablation runs
├── requirements.txt         # Python dependencies
├── src/
│   ├── core/                # Shared utils, metrics, datasets, models, features
│   ├── baseline/            # Audit, EDA, classical ML, DL training, ablations, eval
│   ├── finetune/            # Multi-domain v2 (Universal) → v5 (Omni) training scripts
│   └── reporting/           # Charts, galleries & multi-domain evaluation scripts
├── frontend/                # React 19 + Vite 6 + Tailwind v4 web UI
└── figures/                 # EDA, ablation, XAI, dataset & evolution plots
```

---

## Quickstart

### 1. Clone & Install Dependencies
```powershell
git clone https://github.com/gabi97311/multidomain-satellite-segmentation.git
cd multidomain-satellite-segmentation

python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Run the Web Application (with Pretrained Weights)
Download and extract `checkpoints/` from Google Drive (see section above), then build the frontend and start FastAPI:
```powershell
npm --prefix frontend install
npm --prefix frontend run build
python app.py
```
Open **http://127.0.0.1:8000** in your browser.

### 3. (Optional) Retrain from Scratch
Set your Kaggle credentials as environment variables (never hardcode tokens):
```powershell
$env:KAGGLE_API_TOKEN = "<your_token>"
python run_all.py
```

---

## Tech Stack
- **Deep Learning:** PyTorch (CUDA AMP), `segmentation-models-pytorch` (ResNet-34 U-Net), custom U-Net, SE-UNet, Pixel MLP, Albumentations
- **Classical ML & Tuning:** Scikit-Learn, LightGBM, Optuna (TPE), MLflow (`sqlite:///mlflow.db`)
- **Web App:** FastAPI, Uvicorn, React 19, Vite 6, Tailwind CSS v4, Lucide Icons
