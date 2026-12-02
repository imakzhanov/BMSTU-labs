# -*- coding: utf-8 -*-
"""
Оценка точности по эталонной разметке annotations.json (см. annotate.py).

Формат annotations.json: {"<номер изображения>": {"chair": [[x1,y1,x2,y2], ...], "ellipse": [[x1,y1,x2,y2], ...]}}

Детекция верна (TP), если её рамка пересекается с ещё не занятой эталонной рамкой с IoU >= --iou;
иначе она ложная (FP); эталонные рамки без детекции - пропуски (FN).
Метрики: precision = TP/(TP+FP), recall = TP/(TP+FN), F1, AP (площадь под кривой precision-recall).
Использование: python evaluate.py [--iou 0.5] [--score 0.5]
"""

from __future__ import annotations

import argparse
import json
import sys

from common import ANNOTATIONS, RESULTS, iou


def match_flags(dets: list[dict], gts: list[list[float]], thr: float) -> list[tuple[float, bool]]:
    """Жадное сопоставление по убыванию оценки; возвращает (оценка, верна ли) для каждой детекции."""
    used = [False] * len(gts)
    flags = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        best, best_i = 0.0, -1
        for i, g in enumerate(gts):
            if not used[i]:
                v = iou(d["box"], g)
                if v > best:
                    best, best_i = v, i
        ok = best >= thr
        if ok:
            used[best_i] = True
        flags.append((d["score"], ok))
    return flags


def average_precision(flags: list[tuple[float, bool]], n_gt: int) -> float:
    if n_gt == 0 or not flags:
        return 0.0
    tp = fp = 0
    points = []
    for _, ok in sorted(flags, key=lambda f: -f[0]):
        tp += ok
        fp += not ok
        points.append((tp / n_gt, tp / (tp + fp)))  # (recall, precision)
    ap, prev_r = 0.0, 0.0
    for i, (r, _) in enumerate(points):
        p = max(p for _, p in points[i:])  # интерполяция: максимум precision справа
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--score", type=float, default=0.5)
    args = ap.parse_args()
    if not ANNOTATIONS.exists():
        sys.exit(f"Нет {ANNOTATIONS}. Сначала разметьте изображения: python annotate.py")
    gt = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))

    rows = []
    for method in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        kind = "chair" if method.name.startswith("chairs") else "ellipse"
        flags: list[tuple[float, bool]] = []
        n_gt = 0
        for stem, item in gt.items():
            f = method / f"{stem}.json"
            if not f.exists():
                continue
            boxes = item.get(kind, [])
            n_gt += len(boxes)
            flags += match_flags(json.loads(f.read_text(encoding="utf-8")), boxes, args.iou)
        sel = [ok for s, ok in flags if s >= args.score]
        tp, fp = sum(sel), len(sel) - sum(sel)
        p, r, f1 = prf(tp, fp, n_gt - tp)
        # лучший порог по F1 (у разных моделей шкала оценок разная, особенно у OWLv2)
        best = max(((prf(sum(ok for s, ok in flags if s >= t), sum(not ok for s, ok in flags if s >= t),
                         n_gt - sum(ok for s, ok in flags if s >= t))[2], t)
                    for t in sorted({s for s, _ in flags})), default=(0.0, 0.0))
        rows.append((method.name, kind, n_gt, tp, fp, n_gt - tp, p, r, f1, best[1], best[0],
                     average_precision(flags, n_gt)))

    head = (f"| Метод | Класс | Эталон | TP | FP | FN | Precision | Recall | F1 | "
            f"Лучший порог | F1 при нём | AP@{args.iou} |\n|" + "---|" * 12)
    lines = [head] + [
        f"| {m} | {k} | {n} | {tp} | {fp} | {fn} | {p:.3f} | {r:.3f} | {f1:.3f} | {bt:.2f} | {bf:.3f} | {a:.3f} |"
        for m, k, n, tp, fp, fn, p, r, f1, bt, bf, a in rows]
    text = f"Порог оценки {args.score}, порог IoU {args.iou}\n\n" + "\n".join(lines)
    (RESULTS / "metrics.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
