# -*- coding: utf-8 -*-
"""
Общие функции для лабораторной по компьютерному зрению (вариант 4: стулья и эллипс).

Детектор возвращает список словарей:
    {"box": [x1, y1, x2, y2], "score": float}            - в координатах исходного изображения
    + "ellipse": [[cx, cy], [d1, d2], angle]             - для детекторов эллипсов
Результаты каждого метода: results/<метод>/<изображение>.json и размеченная картинка .jpg
"""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMG_DIR = Path(os.environ.get("CV_IMAGES", ROOT.parents[1] / "cv_zip" / "КомпЗрение"))
RESULTS = ROOT / "results"
ANNOTATIONS = ROOT / "annotations.json"

# Токен Hugging Face (для быстрой загрузки моделей): из переменной HF_TOKEN или файла hf_token.txt рядом
if "HF_TOKEN" not in os.environ and (ROOT / "hf_token.txt").exists():
    os.environ["HF_TOKEN"] = (ROOT / "hf_token.txt").read_text(encoding="utf-8").strip()

# Детекторы сохраняют всё, что выше этого порога; отсечение по порогу делает evaluate.py
MIN_SCORE = 0.1
DRAW_SCORE = 0.5  # рамки слабее этой оценки на картинках не рисуем


# ---------- изображения ----------
def image_paths() -> list[Path]:
    paths = [p for p in IMG_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return sorted(paths, key=lambda p: (int(p.stem) if p.stem.isdigit() else 10**9, p.stem))


def read_image(path: Path) -> np.ndarray:
    """cv2.imread не открывает пути с кириллицей на Windows, поэтому imdecode."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write_image(path: Path, img: np.ndarray) -> None:
    cv2.imencode(".jpg", img)[1].tofile(str(path))


def resize_max(img: np.ndarray, side: int = 1024):
    """Уменьшает изображение так, чтобы большая сторона была не больше side.
    Возвращает (уменьшенное, коэффициент возврата в исходные координаты)."""
    k = max(img.shape[:2]) / side
    if k <= 1:
        return img, 1.0
    return cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA), k


def to_pil(img: np.ndarray):
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


# ---------- предобученные модели Hugging Face ----------
@lru_cache(maxsize=None)
def hf_pipeline(task: str, model: str, device: str | None = None):
    import torch
    from transformers import pipeline
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return pipeline(task, model=model, device=device)


def hf_detect(model: str, img: np.ndarray, label: str = "chair") -> list[dict]:
    """Объектный детектор Hugging Face (DETR, YOLOS, RT-DETR): оставляем только нужный класс COCO."""
    out = hf_pipeline("object-detection", model)(to_pil(img), threshold=MIN_SCORE)
    return [
        {"box": [o["box"]["xmin"], o["box"]["ymin"], o["box"]["xmax"], o["box"]["ymax"]],
         "score": round(float(o["score"]), 4)}
        for o in out if o["label"] == label
    ]


# ---------- эллипсы ----------
def fit_ellipse(cnt: np.ndarray, shape, min_area: float):
    """Вписывает эллипс в контур. Оценка = IoU залитого контура и эллипса, умноженный на штраф за
    отклонение точек контура от эллипса (IoU один не отличает прямоугольник от эллипса: ~0,8)."""
    if len(cnt) < 5 or cv2.contourArea(cnt) < min_area:
        return None
    ellipse = cv2.fitEllipse(cnt)
    (cx, cy), (d1, d2), angle = ellipse
    if min(d1, d2) < 2:
        return None
    t = np.radians(-angle)
    p = cnt.reshape(-1, 2).astype(float) - (cx, cy)
    x = p[:, 0] * np.cos(t) - p[:, 1] * np.sin(t)
    y = p[:, 0] * np.sin(t) + p[:, 1] * np.cos(t)
    residual = float(np.median(np.abs(np.hypot(x / (d1 / 2), y / (d2 / 2)) - 1)))  # 0 - точки точно на эллипсе
    a = np.zeros(shape[:2], np.uint8)
    b = np.zeros(shape[:2], np.uint8)
    cv2.drawContours(a, [cnt], -1, 1, -1)
    cv2.ellipse(b, ellipse, 1, -1)
    union = int((a | b).sum())
    iou_fill = int((a & b).sum()) / union if union else 0.0
    return ellipse, iou_fill * max(0.0, 1 - 8 * residual)


def ellipse_det(ellipse, score: float, k: float) -> dict:
    """Эллипс OpenCV -> детекция в координатах исходного изображения (k - коэффициент масштаба)."""
    (cx, cy), (d1, d2), angle = ellipse
    pts = cv2.ellipse2Poly((int(cx), int(cy)), (int(d1 / 2), int(d2 / 2)), int(angle), 0, 360, 5)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return {
        "box": [round(float(v * k), 1) for v in (x1, y1, x2, y2)],
        "score": round(float(score), 4),
        "ellipse": [[round(cx * k, 1), round(cy * k, 1)], [round(d1 * k, 1), round(d2 * k, 1)], round(angle, 1)],
    }


def iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def nms(dets: list[dict], thr: float = 0.5) -> list[dict]:
    """Убирает дубликаты: из пересекающихся (IoU > thr) рамок остаётся с большей оценкой."""
    kept: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(iou(d["box"], k["box"]) <= thr for k in kept):
            kept.append(d)
    return kept


# ---------- запуск метода на всех изображениях ----------
def draw(img: np.ndarray, dets: list[dict], draw_score: float = DRAW_SCORE) -> np.ndarray:
    out = img.copy()
    t = max(2, max(img.shape[:2]) // 400)
    for d in dets:
        if d["score"] < draw_score:
            continue
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), t)
        if "ellipse" in d:
            (cx, cy), (d1, d2), ang = d["ellipse"]
            cv2.ellipse(out, ((cx, cy), (d1, d2), ang), (0, 0, 255), t)
        cv2.putText(out, f"{d['score']:.2f}", (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, t / 3, (0, 200, 0), t)
    return out


def run(name: str, detect, draw_score: float = DRAW_SCORE) -> None:
    """Применяет detect(img) ко всем изображениям, сохраняет JSON и картинки с рамками."""
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for path in image_paths():
        try:
            img = read_image(path)
            t0 = time.time()
            dets = detect(img)
            dt = time.time() - t0
        except Exception as e:  # ошибка на одной картинке не должна останавливать остальные
            print(f"[{name}] {path.name}: ОШИБКА {e}")
            continue
        total += dt
        out_dir.mkdir(parents=True, exist_ok=True)  # папку могли удалить во время долгого прогона
        (out_dir / f"{path.stem}.json").write_text(
            json.dumps(dets, ensure_ascii=False, indent=1), encoding="utf-8")
        write_image(out_dir / f"{path.stem}.jpg", draw(img, dets, draw_score))
        print(f"[{name}] {path.name}: найдено {sum(d['score'] >= draw_score for d in dets)} "
              f"(с порогом {MIN_SCORE}: {len(dets)}), {dt:.1f} с")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_time.txt").write_text(f"{total:.1f}\n", encoding="utf-8")
    print(f"[{name}] готово, всего {total:.1f} с, результаты в {out_dir}")
