# Полный технический аудит проекта (Context Brief для ChatGPT / Claude / Gemini)

> **Назначение документа:** исчерпывающее описание финального ML/DL-проекта для передачи контекста любой LLM (ChatGPT, Claude, Gemini) при подготовке к защите, разборе вопросов комиссии, ревью кода или дальнейшем развитии проекта. Все цифры ниже — 100% измеренные на реальном оборудовании.

---

## 1. Паспорт проекта
- **Название:** Multi-Class Semantic Segmentation of Aerial & Satellite Imagery (Topic #9, Upper-Intermediate).
- **Автор:** Диас Аубакир (Dias Aubakir), группа `IT1-2307`, МУИТ (IITU, Алматы), индивидуальный проект.
- **Преподаватель:** Зейнел З. Момынкулов (Zeinel Z. Momynkulov).
- **Задача:** многоклассовая попиксельная семантическая сегментация RGB аэро- и спутниковых снимков.
- **Целевая схема (5 активных классов + ignore):**
  - `0: Building` (`#3C1098`, RGB `[60, 16, 152]`)
  - `1: Land` (`#8429F6`, RGB `[132, 41, 246]`)
  - `2: Road` (`#6EC1E4`, RGB `[110, 193, 228]`)
  - `3: Vegetation` (`#FEDD3A`, RGB `[254, 221, 58]`)
  - `4: Water` (`#E2A929`, RGB `[226, 169, 41]`)
  - `255: Unlabeled` (`#9B9B9B`, RGB `[155, 155, 155]` + обнаруженный при аудите `#000000`) — строго исключается (`ignore_index=255`) из функций потерь и всех метрик.

---

## 2. Оборудование и стек технологий

### Аппаратная среда
- **ОС:** Windows 11 (PowerShell).
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (**6 GB VRAM**).
- **CPU:** 12-ядерный процессор.
- **Ускорение без потери точности:** AMP `fp16` (`torch.amp.autocast` + `GradScaler`), `torch.backends.cudnn.benchmark = True`, предкэширование патчей `512×512` на диск в `.npy`, `DataLoader(num_workers=2, pin_memory=True, persistent_workers=True, drop_last=True)`, отключение градиентов на валидации (`@torch.no_grad()`), `Early Stopping (patience=10)`, `LightGBM (n_jobs=-1)`, SHA-256 реестр конфигов (`checkpoints/run_registry.json`, чтобы не обучать идентичный конфиг дважды).

### Backend / ML / DL стек (`.venv`, Python `3.12.10`)
- **Deep Learning:** `PyTorch 2.16.0+cu132`, `torchvision 0.29.2+cu132`, `segmentation-models-pytorch 0.6.0` (ResNet-34 ImageNet encoder), `albumentations 2.0.8`.
- **Classical ML & Tuning:** `scikit-learn`, `lightgbm 4.7.0`, `optuna 5.1.0` (TPE sampler), `joblib`.
- **CV / Data / Plotting:** `opencv-python`, `Pillow`, `numpy`, `pandas`, `pyarrow` (чтение HuggingFace parquet-шардов), `matplotlib`, `seaborn`.
- **Experiment Tracking & Data Access:** `mlflow 3.19.0` (`sqlite:///mlflow.db`), `kagglehub 1.0.4`, `huggingface_hub`.
- **Web Backend & Reporting:** `fastapi 0.168.5`, `uvicorn 0.58.0`, `python-pptx 1.0.2`.

### Frontend стек (`frontend/`)
- **SPA:** `React 19.1.0`, `Vite 6.3.5`, `Tailwind CSS 4.1.7` (`@tailwindcss/vite`), `lucide-react 0.511.0`.
- **Сборка:** `npm --prefix frontend run build` → `frontend/dist/`, раздаётся напрямую из `app.py`.

---

## 3. Датасеты (6 источников, суммарно > 1 млрд размеченных пикселей)

Все сплиты выполнены **строго на уровне родительских тайлов/карт/сцен ДО нарезки на патчи `512×512`** (`seed=42`) — пространственная утечка (spatial data leakage) полностью исключена.

| № | Датасет | Источник и масштаб | Объём в проекте и разбиение | Разметка и роль в проекте |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Dubai MBRSC** *(основной базовый)* | Kaggle (`humansintheloop/semantic-segmentation-of-aerial-imagery`), ~0.3 м/пикс | 8 родительских тайлов → 72 снимка → **540 патчей `512×512`** (~99 млн пикс.). Сплит: Train `Tile 2–7` (54 снимка / 405 патчей), Val `Tile 8` (9 / 135), Test `Tile 1` (9 снимков). 0 MD5/dHash дубликатов (мин. межсплитовое dHash = 19 бит). | 5 классов + Unlabeled (`#000000` найден при аудите и добавлен в `ignore_index`). База для EDA, всех 8 базовых моделей и 12 абляций. |
| **2** | **LandCover.ai** *(Европа)* | Kaggle (`adrianboguszewski/landcoverai`), CVPRW, 25–50 см/пикс | 41 ортофотокарта Польши (`~9000×9500`, 394 км²) → **2 000 патчей** (`29 Train / 6 Val / 6 Test` по картам) + 580 дорожных и 240 водных Train-патчей. | Полная 5-классовая разметка. Убрал «пустынное переобучение» (`v1 → v2 Universal`). |
| **3** | **LoveDA (Urban & Rural)** | HuggingFace (`mrmeepsle/LoveDa`), NeurIPS, 30 см/пикс (Google Earth RGB) | 333 городских тайла `1024×1024` (`253/40/40` → 1 434 разномасштабных патча) + 329 дорожных и 139 речных/прудовых Train-тайлов из отдельных шардов `train-00003..00008`. | Полная 5-классовая разметка (7 классов сведены к 5). Прокачал плотные многоэтажки, проспекты и реки (`v2 → v3 Pro`). |
| **4** | **Massachusetts Roads** | HuggingFace (`asolodin/massachusetts_roads_dataset`), 1 м/пикс | 231 карта `1500×1500` (`169 Train / 14 Val / 48 Test`) → 550 Train / 56 Val / 120 Test патчей (+2px буфер игнорирования на бордюрах). | Бинарная разметка `Road / Non-Road` (коды `11/10`). Обучение через частичную маргинальную функцию потерь (`v3 → v4 Road+`). |
| **5** | **DeepGlobe Land Cover** *(водные сцены)* | HuggingFace (`ratnaonline1/deepglobe-land-cover-classification-dataset`), Maxar 0.5 м/пикс | 117 водных сцен `2448×2448` (сплит по сценам 80/10/10) → 560 Train / 80 Val / 68 Test патчей. | Частичная разметка `Water / Non-Water` (коды `21/20`), чтобы грубый класс `urban_land` не размывал дома и дороги (`v4 → v5 Omni`). |
| **6** | **Global Water Bodies** | Kaggle (`franciscoescobar/satellite-images-of-water-bodies`), 2 841 сцена мира | Стратифицированная выборка: 732 Train / 90 Val / 90 Test патчей (бирюзовые озёра, мутные реки, побережья) + синтез поверхностных волн и ряби (`2–14 px`). | Частичная разметка `Water / Non-Water` (с очисткой JPEG-артефактов на берегах `55..200 → 255`). Научила `v5 Omni` видеть светлые бирюзовые озёра и мутные реки. |

---

## 4. Архитектура проекта (структура файлов)

```text
ML_final_project/
├── config.yaml                          # Единая конфигурация классов, путей, гиперпараметров и MLflow
├── run_all.py                           # Отказоустойчивый последовательный оркестратор с резюмированием (logs/run_state.json)
├── app.py                               # FastAPI backend + хостинг React SPA + 13 моделей + сохранение загрузок (uploads/)
├── split.json                           # Манифест честного сплита Dubai MBRSC по родительским тайлам
├── results.csv                          # Итоговая таблица всех 28 прогонов (13 моделей + 15 абляций/конфигов)
├── mlflow.db / mlruns/                  # Локальная БД MLflow со всеми экспериментами, метриками и артефактами
├── NOTES.md                             # Подробные заметки на русском + 13 вопросов/ответов для защиты
├── PRESENTATION_SCRIPT.md               # Полный текст выступления к 20 слайдам
├── Satellite_Image_Segmentation_Dias_Aubakir_Final_v3.pptx  # Готовая 20-слайдовая презентация (16:9)
│
├── src/                                 # Модульный ML/DL пайплайн (разложен по 4 пакетам)
│   ├── core/                            # Общее ядро (используется везде и в app.py)
│   │   ├── utils.py                     # Конфиг, цвета классов, метрики, сиды
│   │   ├── models.py                    # PixelMLP (1x1), CustomUNet, SEBlock/SE-UNet, smp.Unet(resnet34)
│   │   ├── datasets.py                  # CachedPatchDataset + Albumentations (train-only аугментации)
│   │   ├── losses.py                    # CE, Weighted CE, SoftDiceLoss (FP32), CombinedCEDiceLoss
│   │   └── features.py                  # Экстрактор 27 признаков на пиксель для ML
│   ├── baseline/                        # Базовый пайплайн по ТЗ (Dubai MBRSC, run_all.py)
│   │   ├── check_env.py                 # Проверка ОС, CUDA, RTX 4050 и версий библиотек
│   │   ├── download_and_audit.py        # Загрузка Dubai MBRSC через kagglehub и аудит масок
│   │   ├── split_and_cache.py           # Честный сплит по тайлам, кэш 512x512 .npy, train-only веса
│   │   ├── eda.py                       # 6 графиков EDA (баланс, RGB/HSV/LAB KDE, 2D PCA, dHash)
│   │   ├── train_ml.py                  # Dummy, LogReg, Random Forest, LightGBM + Optuna (30 триалов)
│   │   ├── train_dl.py                  # Обучение 4 базовых нейросетей (AMP, MLflow, SHA-256 реестр)
│   │   ├── ablations.py                 # 12 пофакторных абляций ResNet-34 U-Net (20 эпох)
│   │   └── evaluate.py                  # Единая оценка всех моделей, results.csv, матрицы ошибок, XAI
│   ├── finetune/                        # Поэтапные улучшения v2 -> v5
│   │   ├── download_landcover.py / prep_landcover.py / train_universal.py   # v2 Universal (+LandCover.ai)
│   │   ├── download_loveda.py / prep_loveda.py / train_pro.py               # v3 Pro (+LoveDA Urban)
│   │   ├── eval_tta_model.py                                                # v3 Pro + 8x D4-TTA
│   │   ├── download_road_data.py / prep_road_patches.py / train_roadplus.py # v4 Road+ (+MassRoads)
│   │   └── download_water_data.py / prep_omni_patches.py / train_omni.py / refine_omni_water.py / refine_omni_waves.py  # v5 Omni
│   └── reporting/                       # Сравнения, графики презентации и сборка .pptx
│       ├── precache_weights.py / plot_top3.py / measure_stage_metrics.py
│       └── make_presentation_charts.py / make_dataset_and_stage_charts.py / build_presentation.py
│
├── frontend/                            # React 19 + Vite + Tailwind v4 SPA (светлая тема)
│   └── src/components/
│       ├── SegmentWorkspace.jsx         # Загрузка/Ctrl+V, история фото, режимы 1 модель / Топ-3 / A-B / Все (13), фильтры классов
│       ├── SegmentationCanvas.jsx       # Шторка До/После, Пробел = Оригинал, выбор классов, скачивание PNG
│       ├── BenchmarkDashboard.jsx       # Таблицы results.csv, абляций, эволюции моделей и карточка дорог
│       └── FiguresGallery.jsx           # Галерея всех графиков с категориями и полноэкранным Lightbox (стрелки ←/→)
│
├── checkpoints/                         # Все сохранённые веса (ни один старый чекпоинт не перезаписан!)
│   ├── ml/                              # ml_dummy.joblib, ml_logreg.joblib, ml_rf.joblib, ml_lightgbm.joblib
│   └── dl/                              # pixel_mlp, custom_unet, se_unet, resnet34 (v1), universal (v2), pro (v3), roadplus (v4), omni (v5)
├── cache/                               # Кэшированные 512x512 .npy патчи, split-манифесты и JSON-метрики
├── figures/                             # Графики: eda/, ml/, ablations/, dl_curves/, eval/, top3/, universal/, pro/, roadplus/, omni/, presentation/
└── uploads/                             # Постоянная история пользовательских загрузок с веб-сайта
```

---

## 5. Все модели и результаты

### 5.1. Результаты 12 пофакторных абляций на `U-Net (ResNet-34)` (20 эпох, выбор строго по `Val mIoU`)
- **Функция потерь (`Loss`):** `CE` = `0.7090` | `Weighted CE` = `0.6779` | `Dice` = `0.7226` | **🏆 `CE + Dice` = `0.7251`**
- **Оптимизатор (`Optimizer`):** `Adam @ 3e-4` = `0.7181` | `SGD+Mom @ 3e-4` = `0.3445` | `SGD+Mom @ 1e-2` = `0.6904` | **🏆 `AdamW @ 3e-4` = `0.7251`**
- **Learning Rate (`AdamW`):** `1e-4` = `0.7003` | **🏆 `3e-4` = `0.7251`** | `1e-3` = `0.7098`
- **LR Schedule:** `Constant` = `0.7165` | `Linear` = `0.7167` | `Plateau` = `0.7188` | **🏆 `CosineAnnealingLR` = `0.7251`**

### 5.2. Итоговый бенчмарк всех 13 моделей на базовом тесте `Dubai Test (Tile 1)` (`results.csv`)

| № | Модель | Семейство | Параметры | Dubai Val mIoU | Dubai Test mIoU | Macro Dice | Pixel Acc | Латентность / тайл |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Dummy (Most Frequent) | ML | 0 | 0.0930 | 0.1258 | 0.1545 | 62.91% | 191.4 мс |
| 2 | Logistic Regression (`L-BFGS`) | ML | 0 | 0.5127 | 0.4035 | 0.4945 | 75.54% | 234.2 мс |
| 3 | Random Forest | ML | 0 | 0.5725 | 0.3843 | 0.4745 | 72.90% | 4 731.6 мс |
| 4 | LightGBM (`Optuna 30 trials`) | ML | 0 | 0.5980 | 0.3816 | 0.4861 | 67.53% | 8 772.8 мс |
| 5 | Pixel MLP (`64-32-5`, `1×1`) | DL (без контекста) | 2 597 | 0.3025 | 0.3779 | 0.4479 | 75.93% | 56.3 мс |
| 6 | Custom U-Net (с нуля) | DL 2D CNN | 7.76 млн | 0.7015 | 0.4415 | 0.5400 | 76.95% | 109.2 мс |
| 7 | SE-UNet (с нуля + `SEBlock`) | DL 2D CNN | 7.87 млн | 0.6968 | 0.4529 | 0.5563 | 78.28% | 113.2 мс |
| 8 | **`v1`: U-Net (ResNet-34)** *(лучшая базовая)* | DL Transfer | 24.44 млн | **0.7251** | **0.5668** | 0.6883 | 82.62% | 98.6 мс |
| 9 | `v2`: U-Net (ResNet-34) Universal (+LandCover) | DL 2-Domain | 24.44 млн | 0.7160 | 0.5748 | 0.6945 | 83.71% | 95.9 мс |
| 10 | `v3`: U-Net (ResNet-34) Pro (+LoveDA Urban) | DL 3-Domain | 24.44 млн | 0.7107 | 0.5808 | 0.6952 | 84.11% | 93.4 мс |
| 11 | `v3+TTA`: U-Net (ResNet-34) Pro + TTA (`8× D4`) | DL + TTA | 24.44 млн | 0.7223 | **0.5815** | 0.6887 | **84.52%** | 696.9 мс |
| 12 | `v4`: U-Net (ResNet-34) Road+ (+MassRoads) | DL 4-Domain | 24.44 млн | 0.7018 | 0.5801 | **0.6971** | 83.62% | 106.5 мс |
| 13 | **`v5`: U-Net (ResNet-34) Omni** *(6-Domain)* | DL 6-Domain | 24.44 млн | 0.6966 *(0.7008 с macro-gate)* | 0.5652 *(**0.5719** с macro-gate, Water **0.9534**)* | 0.6763 | 82.93% | **88.2 мс** |

### 5.3. Пошаговая эволюция `v1 → v5` в едином протоколе на 6 независимых тестах (`stage_metrics.json`)

| Версия | Добавленный датасет | Dubai Test (mIoU) | LandCover Европа (mIoU) | LoveDA Города (mIoU) | Massachusetts Дороги (IoU) | DeepGlobe 0.5м Вода (IoU) | Water Bodies Озёра/реки (IoU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | Только Dubai (базовая) | `0.5668` | `0.2012` | `0.1518` | `0.2704` | `0.2274` | `0.3008` |
| **`v2`** | `+ LandCover.ai` | `0.5748` | **`0.7147`** | `0.3656` | `0.3316` | `0.5957` | `0.3234` |
| **`v3`** | `+ LoveDA Urban` | **`0.5808`** | `0.7294` | **`0.6521`** | `0.3439` | `0.5952` | `0.2964` |
| **`v4`** | `+ Massachusetts Roads` | `0.5801` | **`0.7515`** | `0.6391` | **`0.4938`** | `0.6118` | `0.3165` |
| **`v5`** | `+ DeepGlobe 0.5м & Water Bodies` | `0.5652` *(0.5719 gate)* | `0.7407` | `0.6341` | `0.4880` | **`0.6994`** | **`0.5850`** |

---

## 6. Ключевые инженерные решения и методы
1. **Защита от катастрофического забывания:** `Joint Replay` (подмешивание данных всех предыдущих доменов в каждой эпохе), пониженный шаг обучения (`1e-4 → 8e-5 → 6.5e-5`), отбор чекпоинтов строго по многодоменному `Validation`, и `Model Soup` (усреднение весов в пространстве параметров `Pro + Road+` и `Anchor + Wave-Omni`).
2. **Частичная маргинальная функция потерь (`HybridRoadPlusLoss`, `OmniHybridLoss`, `SpectralOmniLoss`):** позволяет совместно обучать единую 5-классовую голову `softmax` на 5-классовых масках и бинарных датасетах (`Road/Non-Road` и `Water/Non-Water`) без псевдометок и без порчи баланса остальных классов.
3. **Бесшовный инференс произвольных снимков (`app.py`):** перекрывающаяся сетка окон `512×512` с шагом `stride=256` и усреднением вероятностей `softmax`; для `Pro + TTA` — 8-ракурсная группа симметрий `D4` + окно Ханна + валидационная калибровка логита дорог (`+0.45`); для `Omni` — валидационно откалиброванный макро-контекст водоёмов (`ms=152, th=0.40`), защищающий локальные здания/дороги/зелень.
4. **Интерпретируемость (XAI):** матрицы ошибок, карты `TP/FP/FN` по границам зданий и дорог, визуализация карт признаков первого свёрточного слоя `Conv1` (`ResNet-34`) и весов/карт канального внимания `SEBlock` (`SE-UNet`), важности 27 признаков `RF/LightGBM` и история оптимизации `Optuna`.

---

## 7. Веб-сервис (`app.py` + `frontend/`)
- **Запуск:** `.venv\Scripts\python.exe app.py` → `http://127.0.0.1:8000` (Swagger UI: `/docs`).
- **API-эндпоинты:** `GET /api/models`, `GET /api/presets`, `GET/POST/DELETE /api/uploads`, `POST /api/segment`, `POST /api/compare`, `POST /segment/image?mode=overlay|mask|side_by_side`, `GET /api/results`, `GET /api/figures`.
- **Возможности UI:** загрузка фото и вставка скриншотов из буфера обмена по `Ctrl + V`, постоянная галерея загруженных фото, 4 режима (`1 модель`, `Топ-3`, `A/B сравнение`, `Все модели` с фильтром GPU), шторка До/После, зажатие `Пробел` для просмотра оригинала, кликабельная фильтрация 5 классов, круговая диаграмма площадей, дашборд метрик и галерея всех графиков с Lightbox.

---

## 8. Честные ограничения и Future Work
- **RGB-ограничение:** в одном оптическом RGB-спектре экстремально мутные глинистые реки и узкие дворовые проезды под сплошной тенью высоток/деревьев остаются сложными для сегментации.
- **Перспективные улучшения:** добавление ближнего инфракрасного канала (`NIR` / индекс `NDVI` со спутников Sentinel-2), архитектуры с глобальным вниманием (`SegFormer` / `Swin-UNet`), постобработка контуров и экспорт в векторный `GeoJSON` для ГИС (QGIS / ArcGIS).
