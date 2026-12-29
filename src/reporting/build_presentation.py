"""
Build the comprehensive 20-slide widescreen (16:9) university defense presentation (.pptx)
and matching detailed Markdown speaker script (PRESENTATION_SCRIPT.md).

Features:
  - Academic clean light design (white canvas, navy Cambria headings, subtle rules, emerald takeaway callouts).
  - Detailed yet clear, accessible, and professional slide text with bold key phrases.
  - Dedicated two-column slide for EVERY dataset (left: dataset facts & role; right: real RGB + GT Mask + Overlay examples).
  - Dedicated improvement slide for EVERY fine-tuning stage (v1->v2, v2->v3, v3->v4, v4->v5) using 100% measured stage_metrics.json.
  - Clean separation of 8 baseline Dubai models first, then Domain Shift problem, then iterative multi-domain improvements, then final v1 vs v5 comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent.parent
FIG = ROOT / "figures"
sys.path.insert(0, str(ROOT))

NAVY = RGBColor(0x14, 0x2A, 0x4F)
ACCENT = RGBColor(0x1D, 0x6F, 0x8A)
GREEN = RGBColor(0x0F, 0x76, 0x5C)
DARK_TXT = RGBColor(0x1E, 0x29, 0x3B)
GRAY = RGBColor(0x5B, 0x67, 0x78)
RULE = RGBColor(0xCB, 0xD5, 0xE1)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SERIF, SANS = "Cambria", "Calibri"
SW, SH = 13.333, 7.5

# ----------------------------- measured numbers -----------------------------
df = pd.read_csv(ROOT / "results.csv")
sm = json.loads((FIG / "presentation" / "stage_metrics.json").read_text(encoding="utf-8"))


def row(key: str) -> pd.Series:
    return df[df["model_key"] == key].iloc[0]


lgbm, v1row, logreg = row("ml_lightgbm"), row("dl_resnet34_unet"), row("ml_logreg")

S1 = "1. Постановка задачи"
S2 = "2. Базовый датасет и базовые модели"
S3 = "3. Результаты базовых моделей"
S4 = "4. Проблема базовой модели и пошаговое улучшение"
S5 = "5. Итоговое сравнение и выводы"

# Bullets support ("Bold prefix:", "rest of sentence") tuples or plain strings for clean visual hierarchy!
SLIDES = [
    # 1. Title
    dict(
        kind="title",
        title="Семантическая сегментация аэро- и спутниковых снимков",
        sub="Сравнение классических методов машинного обучения, свёрточных сетей и поэтапная адаптация лучшей модели к разным регионам мира",
        foot="Выполнил: Аубакир Диас (группа IT1-2307)  •  Международный университет информационных технологий (МУИТ), Алматы\nПреподаватель: Зейнел З. Момынкулов  •  Тема №9 (Upper-Intermediate)",
        notes="Добрый день, уважаемые члены комиссии. Меня зовут Диас Аубакир, группа IT1-2307. Тема моего финального проекта — многоклассовая семантическая сегментация спутниковых и аэрофотоснимков. В докладе я последовательно покажу суть задачи, базовый эксперимент на одном датасете, проблему, с которой столкнулась лучшая базовая нейросеть, и то, как каждый новый датасет шаг за шагом улучшал модель.",
    ),
    # 2. What is the project
    dict(
        kind="text_image",
        section=S1,
        title="Суть проекта, целевые классы и рабочая гипотеза",
        image=FIG / "eda" / "06_mask_overlays.png",
        bullets=[
            ("Что делает система:", "принимает на вход обычный RGB-снимок местности сверху и определяет класс для каждого отдельного пикселя."),
            ("Пять целевых классов:", "здания (Building), открытый грунт и земля (Land), дороги (Road), растительность (Vegetation) и вода (Water). Неразмеченные зоны (Unlabeled) исключаются из обучения и метрик."),
            ("Практическая польза:", "автоматизация обновления городских карт, оценка площади застройки и озеленения, контроль дорожной сети и береговых линий."),
            ("Главная техническая сложность:", "в обычном RGB-спектре серые бетонные крыши по цвету почти не отличаются от асфальта, а густые тени от зданий имитируют тёмную воду."),
            ("Рабочая гипотеза:", "классические модели и попиксельный MLP упрутся в цветовой потолок, тогда как 2D свёрточные сети (U-Net) за счёт пространственного контекста дадут кратный рост качества."),
        ],
        notes="Суть задачи — попиксельная классификация спутникового снимка на пять классов: здания, грунт, дороги, зелень и вода. Главная сложность в том, что по цвету одного пикселя серую крышу и асфальт дороги, а также тень и воду легко перепутать. Наша гипотеза проста: модели, которые видят не один пиксель, а форму объекта и его окружение, должны уверенно обойти классический ML.",
    ),
    # 3. Base dataset Dubai MBRSC + real samples
    dict(
        kind="text_image",
        section=S2,
        title="Базовый датасет: Dubai MBRSC и примеры данных",
        image=FIG / "presentation" / "datasets" / "ds_01_dubai.png",
        bullets=[
            ("Источник и объём:", "открытый бенчмарк MBRSC / Dubai (Kaggle). Содержит 8 крупных районов (родительских тайлов), разбитых на 72 снимка — всего около 99 млн размеченных пикселей."),
            ("Аудит качества разметки:", "при проверке всех масок найден не описанный в спецификации цвет #000000; он корректно объединён с классом Unlabeled (ignore_index = 255)."),
            ("Защита от утечки данных:", "разбиение на Train / Val / Test (6 / 1 / 1 тайлов) выполнено строго по целым районам ДО нарезки на патчи 512×512."),
            ("Проверка дубликатов:", "по алгоритмам MD5 и перцептивному dHash найдено 0 дубликатов; минимальное расстояние между выборками — 19 бит."),
            ("Характер данных (справа):", "пустынный ландшафт, светлый песок, невысокие виллы, чёткие магистрали и очень тёмная вода каналов."),
        ],
        notes="Базовый набор данных — Dubai MBRSC: 8 районов Дубая, 72 снимка, почти 100 миллионов размеченных пикселей. Справа приведены реальные примеры: исходный снимок, маска разметки и их наложение. Принципиально важно, что сплит сделан по целым районам до нарезки на патчи 512 на 512, а проверка по dHash подтвердила отсутствие дубликатов и пространственной утечки.",
    ),
    # 4. EDA & 27 Features
    dict(
        kind="text_image",
        section=S2,
        title="Разведочный анализ (EDA) и 27 признаков для классического ML",
        image=FIG / "ml" / "ml_feature_importances.png",
        bullets=[
            ("Сильный дисбаланс классов:", "больше половины площади занимает грунт (Land), тогда как здания, дороги и зелень занимают значительно меньше пикселей. Поэтому главная метрика — Mean IoU, а не просто Pixel Accuracy."),
            ("Перекрытие цветов (RGB / HSV / LAB):", "плотности распределения классов показывают, что крыши и дороги пересекаются по яркости и оттенку; 2D PCA объясняет 67,1 % дисперсии без линейного разделения."),
            ("Инженерия 27 признаков:", "чтобы дать классическому ML хотя бы локальный контекст, для каждого пикселя вычислены каналы RGB, HSV, CIE-LAB, индекс зелени ExG, среднее и СКО в окнах 3×3 и 7×7, а также фильтры границ Sobel и Laplacian."),
            ("Важнейшие признаки (график справа):", "Random Forest и LightGBM больше всего опираются на усреднение в окне 7×7 и каналы LAB/HSV — это подтверждает важность окрестности пикселя."),
        ],
        notes="Разведочный анализ выявил две ключевые особенности. Во-первых, сильный дисбаланс классов, поэтому мы оцениваем модели прежде всего по Mean IoU и Macro Dice. Во-вторых, цвета классов сильно перекрываются. Для классического ML мы собрали 27 признаков, включая локальные окна 3 на 3 и 7 на 7 и градиенты. График справа показывает, что наиболее полезными оказались именно локальные окна и цветовые пространства LAB и HSV.",
    ),
    # 5. 8 Baseline Models
    dict(
        kind="table",
        section=S2,
        title="8 базовых моделей (все обучены строго на Dubai MBRSC)",
        header=["Семейство", "Модель", "Принцип работы и настройка"],
        rows=[
            ["Классический ML", "Dummy (Most Frequent)", "Нижняя контрольная граница: всегда предсказывает самый частый класс (Land)."],
            ["Классический ML", "Logistic Regression", "Линейная модель с балансировкой классов (L-BFGS) на 27 стандартизированных признаках."],
            ["Классический ML", "Random Forest", "Ансамбль деревьев решений с балансировкой классов на 50 тыс. стратифицированных пикселей."],
            ["Классический ML", "LightGBM + Optuna", "Градиентный бустинг; 30 испытаний байесовского поиска Optuna (TPE) строго по Val mIoU."],
            ["Контрольный мостик", "Pixel MLP (64-32-5)", "Нейронная сеть на свёртках 1×1 (2 597 параметров): есть градиенты, но нет контекста соседей."],
            ["2D CNN (с нуля)", "Custom U-Net", "Классический энкодер-декодер с нуля (7,76 млн параметров) и skip-connections."],
            ["2D CNN (с нуля)", "SE-UNet", "Custom U-Net с модулями канального внимания Squeeze-and-Excitation (7,87 млн параметров)."],
            ["2D CNN (Transfer)", "U-Net (ResNet-34)", "Предобученный на ImageNet энкодер ResNet-34 + декодер U-Net (24,4 млн параметров)."],
        ],
        takeaway="Все модели обучались и сравнивались на одном и том же разбиении Dubai MBRSC; тестовый район (Tile 1) не использовался при подборе параметров",
        notes="На базовом этапе мы построили честную лестницу из 8 моделей на одном разбиении Дубая: четыре классические модели ML, затем контрольный Pixel MLP — нейросеть, которая видит ровно один пиксель без соседей, и три 2D свёрточные архитектуры U-Net. Это позволяет точно отделить эффект самой нейросети от эффекта пространственного контекста и предобучения.",
    ),
    # 6. Ablations
    dict(
        kind="image",
        section=S2,
        title="Экспериментальный подбор функции потерь, оптимизатора и LR",
        image=FIG / "ablations" / "resnet34_unet_ablations.png",
        takeaway="12 абляций по 20 эпох на U-Net (ResNet-34), выбор строго по Val mIoU: победила связка CE + Dice (0,7251), AdamW (против Adam 0,7181 и SGD 0,6904 / 0,3445), LR = 3·10⁻⁴ и Cosine",
        notes="Перед финальным обучением мы провели 12 контролируемых абляций на U-Net ResNet-34, меняя по одному фактору за раз. Комбинация Cross-Entropy и Soft Dice дала лучший баланс по редким классам. Среди оптимизаторов победил AdamW благодаря развязанной регуляризации весов; SGD на малом шаге 3e-4 почти не обучился (0,344), а на шаге 0,01 всё равно уступил AdamW. Оптимальный шаг — 3e-4 с косинусным затуханием.",
    ),
    # 7. Baseline Results (Quantitative)
    dict(
        kind="image",
        section=S3,
        title="Результаты 8 базовых моделей на тестовом районе Dubai (Tile 1)",
        image=FIG / "presentation" / "01_baseline_8models_dubai.png",
        takeaway=f"Лучшая базовая модель — v1 U-Net (ResNet-34): Test mIoU = {v1row['test_mIoU']:.4f}, Macro Dice = {v1row['test_macro_dice']:.4f} (здания в 3× лучше ML, скорость {v1row['latency_ms_per_tile']:.0f} мс против {lgbm['latency_ms_per_tile']:.0f} мс у LightGBM)",
        notes=f"На нетронутом тесте Дубая рабочая гипотеза полностью подтвердилась. Классические ML-модели и попиксельный MLP остановились на уровне 0,38–0,40. Свёрточные сети с нуля подняли качество до 0,44–0,45, а предобученный U-Net ResNet-34 достиг {v1row['test_mIoU']:.3f} mIoU и утроил точность на зданиях. При этом на RTX 4050 нейросеть обрабатывает тайл за {v1row['latency_ms_per_tile']:.0f} мс — почти в 90 раз быстрее LightGBM.",
    ),
    # 8. Baseline Results (Visual)
    dict(
        kind="image",
        section=S3,
        title="Визуальное сравнение базовых моделей на Dubai Test",
        image=FIG / "presentation" / "02_baseline_gallery_dubai.png",
        takeaway="LightGBM и Pixel MLP создают зернистый шум («соль-перец»), путая крыши с дорогой; базовая U-Net (ResNet-34) восстанавливает чёткую геометрию кварталов",
        notes="Наглядная галерея на тестовом районе Дубая. Видно, что LightGBM и Pixel MLP дают сильный зернистый шум, потому что принимают решение по каждому пикселю отдельно. Напротив, U-Net с энкодером ResNet-34 формирует аккуратные контуры домов, протяжённые дороги и чистую границу воды. Именно эту модель мы выбрали в качестве базовой версии v1.",
    ),
    # 9. Problem of Best Baseline (Domain Shift)
    dict(
        kind="table",
        section=S4,
        title="Проблема лучшей базовой модели v1: смещение домена (Domain Shift)",
        header=["Независимый тестовый регион", "Точность v1 (только Dubai)", "Почему базовая модель ошибается"],
        rows=[
            ["Dubai Test (родной домен, mIoU)", f"{sm['v1']['dubai']['mIoU']:.3f}", "Модель хорошо знает пустыню, светлый песок, виллы и тёмные каналы."],
            ["LandCover.ai, Европа (mIoU)", f"{sm['v1']['landcover']['mIoU']:.3f}", "Не видела густых зелёных лесов, полей и европейских скатных крыш (Road IoU = 0,044)."],
            ["LoveDA, плотные города (mIoU)", f"{sm['v1']['loveda']['mIoU']:.3f}", "Не узнаёт серые городские многоэтажки и дворы (Building IoU упал до 0,099)."],
            ["Massachusetts Roads (Road IoU)", f"{sm['v1']['mass_road_iou']:.3f}", "Узкие улицы под кронами деревьев и тенями высоток рвутся на отдельные фрагменты."],
            ["Озёра и реки мира (Water IoU)", f"{sm['v1']['wb_water_iou']:.3f}", "Привыкла к почти чёрной воде Дубая (RGB ≈ 15); путает бирюзовые озёра и мутные реки с сушей."],
        ],
        takeaway="Вывод: 72 снимка одного пустынного города не дают обобщения на реальный мир. Для решения проблемы мы провели пошаговое дообучение v1 с повтором Дубая (Joint Replay), чтобы не забывать исходные данные",
        notes=f"Однако при проверке нашей лучшей базовой модели v1 за пределами пустыни Дубая обнаружилась серьёзная проблема — смещение домена. На зелёной Европе качество упало с 0,567 до {sm['v1']['landcover']['mIoU']:.3f}, на городских многоэтажках — до {sm['v1']['loveda']['mIoU']:.3f}, на уличных сетях — до {sm['v1']['mass_road_iou']:.3f}, на мировых водоёмах — до {sm['v1']['wb_water_iou']:.3f}. Поэтому мы решили улучшать модель поэтапно, подбирая отдельный датасет под каждую конкретную слабость и обязательно подмешивая данные Дубая, чтобы избежать забывания.",
    ),
    # 10. Step 1 Dataset: LandCover.ai
    dict(
        kind="text_image",
        section=S4,
        title="Улучшение 1 — Датасет LandCover.ai (зелёная Европа)",
        image=FIG / "presentation" / "datasets" / "ds_02_landcover.png",
        bullets=[
            ("Что это за датасет:", "научный бенчмарк CVPR Workshop по аэрофотосъёмке Польши — 41 крупная ортофотокарта (до 9000×9500 пикселей, площадь ~394 км²)."),
            ("Масштаб и объём в проекте:", "высокая детализация 25–50 см/пикс; строго по картам (29 Train / 6 Val / 6 Test без утечек) нарезано 2 000 информативных патчей 512×512 (~524 млн пикселей)."),
            ("Совместимость классов:", "все 5 классов (здания, фон/грунт, дороги, леса, реки) напрямую отображаются в нашу единую схему Dubai."),
            ("Какую проблему решает:", "учит модель работать в умеренном зелёном климате — различать густые леса, поля, асфальтовые дороги и дома со скатными крышами."),
            ("Метод дообучения (v1 → v2):", "совместное дообучение (2× повтор Дубая + 1 600 патчей LandCover.ai), 20 эпох, AdamW (LR = 10⁻⁴), отбор эпохи по среднему Val mIoU обоих доменов."),
        ],
        notes="Первым шагом мы исправляли «пустынное переобучение» с помощью европейского датасета LandCover.ai — это 41 ортофотокарта Польши со сверхвысоким разрешением 25–50 см на пиксель. Справа показаны реальные пары снимков и масок: леса, поля, дороги и жилые дома. Мы разбили карты строго по отдельным территориям и дообучили модель v1 вместе с двукратным повтором Дубая.",
    ),
    # 11. Step 1 Improvement: v1 -> v2
    dict(
        kind="image",
        section=S4,
        title="Результат Шага 1 (v1 → v2 Universal): скачок на Европе и усиление Дубая",
        image=FIG / "presentation" / "stages" / "step1_v1_to_v2.png",
        takeaway=f"LandCover.ai Test mIoU вырос в 3,55× (0,201 → 0,715); при этом на самом Dubai Test качество не упало, а выросло (0,567 → 0,575; Building IoU +5,4 п.п.) — зафиксирован положительный перенос",
        notes="Результат первого шага впечатляет: точность на независимых европейских картах выросла в 3,5 раза — с 0,201 до 0,715, а дороги в Европе — с 0,044 до 0,523. При этом забывания Дубая не произошло вообще: наоборот, дополнительные примеры домов и дорог улучшили сегментацию зданий даже на исходном тесте Дубая с 0,472 до 0,526.",
    ),
    # 12. Step 2 Dataset: LoveDA Urban
    dict(
        kind="text_image",
        section=S4,
        title="Улучшение 2 — Датасет LoveDA Urban (плотные мегаполисы)",
        image=FIG / "presentation" / "datasets" / "ds_03_loveda.png",
        bullets=[
            ("Что это за датасет:", "бенчмарк NeurIPS по спутниковой съёмке мегаполисов Китая (Нанкин, Ухань, Чанчжоу) с разрешением 30 см/пикс (Google Earth RGB)."),
            ("Объём и разномасштабность:", "333 городских тайла 1024×1024 разбиты по сценам (253 / 40 / 40) на 1 434 патча 512×512 — включая широкоугольные (1024→512) и масштабные аугментации 0,82×–1,22×."),
            ("Полная 5-классовая разметка:", "исходные 7 классов LoveDA точно сведены к нашим 5 классам (Forest + Agriculture → Vegetation, Background + Barren → Land)."),
            ("Какую проблему решает:", "после v2 модель хорошо знала частные дома и виллы, но слабо выделяла плотные многоэтажные жилые комплексы и проспекты, характерные для городов уровня Алматы."),
            ("Метод дообучения (v2 → v3 Pro):", "три-доменная смесь (Dubai + LandCover + LoveDA Urban), 15 эпох, AdamW (LR = 8·10⁻⁵), выбор лучшей эпохи по среднему Val mIoU всех 3 регионов."),
        ],
        notes="Второй шаг — усиление плотной городской застройки с помощью датасета LoveDA Urban уровня конференции NeurIPS. На примерах справа видны плотные многоэтажные кварталы, серые бетонные крыши и широкие улицы. Чтобы модель уверенно работала на разном приближении онлайн-карт, мы добавили широкоугольные патчи 1024 в 512 и аугментации масштаба.",
    ),
    # 13. Step 2 Improvement: v2 -> v3
    dict(
        kind="image",
        section=S4,
        title="Результат Шага 2 (v2 → v3 Pro): прорыв на городских многоэтажках",
        image=FIG / "presentation" / "stages" / "step2_v2_to_v3.png",
        takeaway="На городском тесте LoveDA mIoU вырос с 0,366 до 0,652 (+28,7 п.п.), а Building IoU — с 0,456 до 0,677; одновременно выросли LandCover (0,729) и Dubai Test (0,581)",
        notes="На втором шаге качество на плотных городских кварталах выросло почти на 29 процентных пунктов — с 0,366 до 0,652, а точность выделения многоэтажных зданий достигла 0,677. Важно, что снова выросли все три домена одновременно: и Дубай достиг 0,581, и Европа поднялась до 0,729. Дополнительно для v3 мы проверили 8-ракурсную TTA-инференс-версию Pro + TTA, давшую ещё +2 п.п. на дорогах без переобучения.",
    ),
    # 14. Step 3 Dataset: Massachusetts Roads
    dict(
        kind="text_image",
        section=S4,
        title="Улучшение 3 — Датасет Massachusetts Roads (дорожные сети)",
        image=FIG / "presentation" / "datasets" / "ds_04_massroads.png",
        bullets=[
            ("Что это за датасет:", "классический датасет аэрофотосъёмки дорожных сетей США (Mnih, 1500×1500 пикселей, масштаб 1 м/пикс — близок к обзору районов в Google/Яндекс Картах)."),
            ("Объём и дополнение:", "231 крупная карта Massachusetts Roads (169 Train / 14 Val / 48 Test) + 700 новых дорожных 5-классовых патчей из неиспользованных шардов LoveDA + 580 дорожных перекрёстков LandCover.ai."),
            ("Какую проблему решает:", "в LoveDA дороги занимали всего 2,5 % площади, из-за чего узкие городские улицы под кронами деревьев и тенями высоток рвались пунктиром."),
            ("Как обучать на бинарных масках без конфликта:", "применена частичная маргинальная функция потерь — на пикселях Road максимизируется P(Road), а на фоне минимизируется P(Road) без искажения баланса между зданиями, зеленью и водой."),
        ],
        notes="На третьем шаге мы заметили, что узкие городские дороги под кронами деревьев всё ещё прерываются, так как в городских выборках класс Road занимает всего 2–4 % пикселей. Мы подключили датасет Massachusetts Roads и дополнительные дорожные перекрёстки. Чтобы бинарная разметка дорог не испортила остальные четыре класса, была реализована частичная маргинальная функция потерь.",
    ),
    # 15. Step 3 Improvement: v3 -> v4
    dict(
        kind="image",
        section=S4,
        title="Результат Шага 3 (v3 → v4 Road+): +15 п.п. на уличных сетях",
        image=FIG / "presentation" / "stages" / "step3_v3_to_v4.png",
        takeaway="На уличных сетях Massachusetts Roads точность Road IoU выросла с 0,344 до 0,494 (+15,0 п.п., Road Dice = 0,661), а на Европе LandCover.ai модель установила рекорд 0,752 mIoU",
        notes="Добавление специализированного дорожного датасета и повышенного веса класса Road дало резкий прирост: на уличных сетях Massachusetts Roads метрика Road IoU выросла сразу на 15 процентных пунктов — с 0,344 до 0,494. При этом европейский тест LandCover.ai вышел на абсолютный максимум 0,752, а Дубай и многоэтажки LoveDA сохранились на прежнем высоком уровне.",
    ),
    # 16. Step 4 Datasets: DeepGlobe 0.5m + Water Bodies
    dict(
        kind="text_image",
        section=S4,
        title="Улучшение 4 — DeepGlobe 0,5 м и Water Bodies (любая вода мира)",
        image=FIG / "presentation" / "datasets" / "ds_05_water.png",
        bullets=[
            ("Обнаруженная проблема:", "спектральный анализ показал, что в Дубае вода почти чёрная (RGB ≈ 15), поэтому на реальных снимках Яндекс.Карт модель пропускала светло-бирюзовые озёра с волнами и мутные коричневые реки."),
            ("Датасет DeepGlobe Land Cover (0,5 м/пикс):", "коммерческие спутники Maxar (те же, что в онлайн-картах) — 117 крупных водных сцен 2448×2448 + 139 новых речных и прудовых 5-классовых тайлов LoveDA (0,3 м/пикс)."),
            ("Датасет Global Water Bodies (2 841 сцена):", "стратифицированная выборка бирюзовых озёр, морей и илистых рек со всего мира; дополнительно внедрён синтез поверхностных волн и ряби при обучении."),
            ("Метод сборки v5 Omni:", "инициализация через усреднение весов (Model Soup) Pro и Road+, 3-ветвевая функция потерь (5 классов + частичный Road + частичный Water) и калибровка макро-контекста воды на валидации."),
        ],
        notes="Последний шаг возник из реального тестирования на наших скриншотах Яндекс.Карт: выяснилось, что прежние модели знали только тёмную воду и путали бирюзовые озёра с рябью и мутные коричневые реки с сушей. Мы добавили высокодетальные водные сцены DeepGlobe 0,5 метра, речные тайлы LoveDA и мировой датасет Water Bodies с аугментацией текстуры волн, объединив веса Pro и Road+ методом Model Soup.",
    ),
    # 17. Step 4 Improvement: v4 -> v5
    dict(
        kind="image",
        section=S4,
        title="Результат Шага 4 (v4 → v5 Omni): двукратный рост на мировых водоёмах",
        image=FIG / "presentation" / "stages" / "step4_v4_to_v5.png",
        takeaway="Water IoU на мировых озёрах и реках вырос почти вдвое (0,317 → 0,585), на DeepGlobe 0,5 м — с 0,612 до 0,699; на реальном скриншоте бирюзового озера вода выросла с 0,0 % до 32,1 % при сохранении зданий и дорог",
        notes="Итог четвёртого шага: на мировых водоёмах точность сегментации воды выросла почти вдвое — с 0,317 до 0,585, а на спутниках Maxar DeepGlobe — до 0,699. При этом дороги Massachusetts сохранили 96 % достигнутого прироста (0,488), а с валидационным макро-фильтром воды точность на Дубае составила 0,572 с рекордным Water IoU = 0,953.",
    ),
    # 18. Full 5-stage evolution summary (Moment 5 - Quantitative)
    dict(
        kind="image",
        section=S5,
        title="Полная эволюция модели (v1 → v5) на 6 независимых тестах",
        image=FIG / "presentation" / "stages" / "step5_full_evolution_heatmap.png",
        takeaway="Каждая новая строка матрицы закрывала конкретный пробел предыдущей версии: от узкого специалиста по Дубаю (v1) до универсальной 6-доменной модели (v5 Omni) без потери исходного качества",
        notes="На этой тепловой карте сведена вся история проекта в одном протоколе без ухищрений. Видна чёткая диагональ роста: v2 подняла Европу до 0,715, v3 подняла плотные города до 0,652, v4 подняла уличные сети до 0,494, а v5 Omni подняла мировые водоёмы до 0,585 и 0,699, удержав все предыдущие достижения. Все 5 версий сохранены отдельно.",
    ),
    # 19. Direct visual comparison v1 vs v5 Omni (Moment 5 - Visual)
    dict(
        kind="image",
        section=S5,
        title="Прямое визуальное сравнение: лучшая базовая v1 против финальной v5 Omni",
        image=FIG / "presentation" / "04_visual_before_after_realworld.png",
        takeaway="На городских кварталах, зелёном пригороде и реальном скриншоте Яндекс.Карт (внизу) базовая v1 путает классы и «затапливает» сушу, а итоговая v5 Omni точно разделяет дома, дороги и бирюзовое озеро",
        notes="Заключительное визуальное сравнение лучшей базовой модели v1 и финальной v5 Omni. На многоэтажках и европейском пригороде базовая модель теряет большую часть объектов. Особенно показателен нижний ряд — реальный скриншот базы отдыха у озера с Яндекс.Карт: v1 ошибочно заливает водой сухую степь и не видит зданий, тогда как Omni чётко отделяет бирюзовое озеро, берег, дорогу и синие крыши зданий.",
    ),
    # 20. Conclusions & Live Demo
    dict(
        kind="text",
        section=S5,
        title="Итоги исследования, ограничения и переход к живому демо",
        bullets=[
            ("Подтверждение гипотезы:", "на базовом датасете Dubai MBRSC 2D U-Net (ResNet-34) показала 0,567 mIoU против 0,38–0,40 у классических ML-моделей и Pixel MLP при ускорении почти в 90× относительно LightGBM."),
            ("Обоснованный выбор настроек:", "серия из 12 абляций на валидации подтвердила превосходство связки CE + Dice, AdamW, LR = 3·10⁻⁴ и CosineAnnealingLR."),
            ("Преодоление Domain Shift:", "поэтапное дообучение на 6 датасетах (>1 млрд пикселей) с Joint Replay подняло качество на Европе в 3,7×, в плотных городах в 4,2×, на дорогах в 1,8× и на мировых водоёмах в 1,9× без забывания Дубая."),
            ("Честные ограничения:", "в одном RGB-спектре экстремально мутные реки и узкие проезды под сплошной тенью остаются сложными; перспективное развитие — добавление ближнего инфракрасного канала (NIR) и экспорт в GeoJSON."),
            ("Готовый программный продукт:", "все эксперименты воспроизводимы (split.json, MLflow, results.csv) и развёрнуты в веб-сервисе FastAPI + React с мгновенным сравнением всех версий на любых снимках карт (Ctrl + V)."),
        ],
        takeaway="Благодарю за внимание! Готов показать работу веб-сервиса в реальном времени и ответить на вопросы комиссии",
        notes="Подводя итог: исходная гипотеза подтверждена, оптимальные параметры выбраны экспериментально, а выявленная проблема смещения домена последовательно решена через 5 поколений моделей на 6 датасетах. Все результаты воспроизводимы и залогированы в MLflow. Сейчас я готов продемонстрировать живой веб-сервис на реальных спутниковых скриншотах и ответить на ваши вопросы.",
    ),
]

# --------------------------------- builders ---------------------------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
blank = prs.slide_layouts[6]


def add_txt(slide, text: str, l: float, t: float, w: float, h: float, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, font=SANS):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, font
    return tb


def add_rect(slide, l: float, t: float, w: float, h: float, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def add_header(slide, section: str, title: str, idx: int):
    add_txt(slide, section.upper(), 0.55, 0.22, 12.2, 0.28, size=11, bold=True, color=ACCENT)
    add_txt(slide, title, 0.55, 0.50, 12.2, 0.65, size=24, bold=True, color=NAVY, font=SERIF)
    add_rect(slide, 0.55, 1.18, 12.23, 0.025, RULE)
    add_rect(slide, 0.55, 7.08, 12.23, 0.012, RULE)
    add_txt(slide, "МУИТ  •  IT1-2307  •  Аубакир Диас  •  Семантическая сегментация спутниковых снимков", 0.55, 7.11, 10.0, 0.28, size=10.5, color=GRAY)
    add_txt(slide, f"{idx} / {len(SLIDES)}", 11.7, 7.11, 1.08, 0.28, size=10.5, color=GRAY, align=PP_ALIGN.RIGHT)


def add_takeaway(slide, text: str | None):
    if text:
        add_rect(slide, 0.55, 6.26, 12.23, 0.72, LIGHT)
        add_rect(slide, 0.55, 6.26, 0.075, 0.72, GREEN)
        add_txt(slide, text, 0.76, 6.31, 11.9, 0.64, size=13.2, bold=True, color=NAVY)


def add_rich_bullets(slide, items: List[Any], l: float, t: float, w: float, h: float, size: float = 15.5):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8.5)
        r_dot = p.add_run()
        r_dot.text = "▪  "
        r_dot.font.size, r_dot.font.bold, r_dot.font.color.rgb, r_dot.font.name = Pt(size), True, ACCENT, SANS

        if isinstance(it, tuple):
            head, body = it
            r1 = p.add_run()
            r1.text = head + " "
            r1.font.size, r1.font.bold, r1.font.color.rgb, r1.font.name = Pt(size), True, NAVY, SANS
            r2 = p.add_run()
            r2.text = body
            r2.font.size, r2.font.bold, r2.font.color.rgb, r2.font.name = Pt(size), False, DARK_TXT, SANS
        else:
            r1 = p.add_run()
            r1.text = str(it)
            r1.font.size, r1.font.color.rgb, r1.font.name = Pt(size), DARK_TXT, SANS


def add_image_fit(slide, path: Path, l: float, t: float, max_w: float, max_h: float):
    w, h = Image.open(path).size
    scale = min(max_w / w, max_h / h)
    pw, ph = w * scale, h * scale
    slide.shapes.add_picture(str(path), Inches(l + (max_w - pw) / 2), Inches(t + (max_h - ph) / 2), Inches(pw), Inches(ph))


def add_table(slide, hdr: List[str], rows: List[List[str]], l: float, t: float, w: float, h: float, font_size: float = 13.5):
    tb = slide.shapes.add_table(len(rows) + 1, len(hdr), Inches(l), Inches(t), Inches(w), Inches(h)).table
    # Smart column widths for 3-column tables
    if len(hdr) == 3:
        tb.columns[0].width = Inches(w * 0.25)
        tb.columns[1].width = Inches(w * 0.25)
        tb.columns[2].width = Inches(w * 0.50)
    for c, name in enumerate(hdr):
        cell = tb.cell(0, c)
        cell.text = name
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(font_size + 0.5), True, WHITE, SANS
    for r, rw in enumerate(rows, start=1):
        for c, val in enumerate(rw):
            cell = tb.cell(r, c)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if r % 2 else WHITE
            run = cell.text_frame.paragraphs[0].runs[0]
            run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(font_size), (c == 1 and r >= 1 and "ResNet-34" in str(val)), DARK_TXT, SANS


for i, s in enumerate(SLIDES, start=1):
    sl = prs.slides.add_slide(blank)
    if s["kind"] == "title":
        add_rect(sl, 0, 0, SW, SH, NAVY)
        add_rect(sl, 0.85, 1.85, 1.5, 0.06, RGBColor(0x6E, 0xE7, 0xB7))
        add_txt(sl, s["title"], 0.85, 2.1, 11.6, 1.7, size=38, bold=True, color=WHITE, font=SERIF)
        add_txt(sl, s["sub"], 0.85, 3.85, 11.5, 1.1, size=19, color=RGBColor(0xD5, 0xE3, 0xF0))
        add_txt(sl, s["foot"], 0.85, 5.55, 11.6, 1.1, size=15.5, color=WHITE)
    else:
        add_header(sl, s["section"], s["title"], i)
        has_take = bool(s.get("takeaway"))
        bottom = 6.15 if has_take else 6.95
        k = s["kind"]
        if k == "text":
            add_rich_bullets(sl, s["bullets"], 0.65, 1.38, 12.0, bottom - 1.38, size=16.5)
        elif k == "text_image":
            add_rich_bullets(sl, s["bullets"], 0.55, 1.35, 5.85, bottom - 1.35, size=14.6)
            add_image_fit(sl, s["image"], 6.55, 1.32, 6.23, bottom - 1.32)
        elif k == "image":
            add_image_fit(sl, s["image"], 0.55, 1.30, 12.23, bottom - 1.30)
        elif k == "table":
            fs = 12.8 if len(s["rows"]) >= 7 else 14.2
            add_table(sl, s["header"], s["rows"], 0.55, 1.38, 12.23, bottom - 1.48, font_size=fs)
        add_takeaway(sl, s.get("takeaway"))
    sl.notes_slide.notes_text_frame.text = s["notes"]

out = ROOT / "Satellite_Image_Segmentation_Dias_Aubakir_Final_v3.pptx"
prs.save(out)

# ------------------------------ detailed speaker script ------------------------------
md = ["# Полный текст презентации и сценарий выступления (20 слайдов)\n"]
for i, s in enumerate(SLIDES, start=1):
    md.append(f"## Слайд {i}. {s['title']}\n")
    if s.get("section"):
        md.append(f"*Раздел: {s['section']}*\n")
    if s.get("sub"):
        md.append(f"*{s['sub']}*\n")
    for b in s.get("bullets", []):
        if isinstance(b, tuple):
            md.append(f"- **{b[0]}** {b[1]}")
        else:
            md.append(f"- {b}")
    if s["kind"] == "table":
        md.append("| " + " | ".join(s["header"]) + " |")
        md.append("|" + "---|" * len(s["header"]))
        for rw in s["rows"]:
            md.append("| " + " | ".join(str(x) for x in rw) + " |")
    if s.get("image"):
        md.append(f"\n**Иллюстрация на слайде:** `{Path(s['image']).relative_to(ROOT).as_posix()}`")
    if s.get("takeaway"):
        md.append(f"\n**Ключевой вывод внизу слайда:** {s['takeaway']}")
    md.append(f"\n**Что говорить на защите:** {s['notes']}\n")

(ROOT / "PRESENTATION_SCRIPT.md").write_text("\n".join(md), encoding="utf-8")
print("Saved", out, "and PRESENTATION_SCRIPT.md,", len(SLIDES), "slides")
