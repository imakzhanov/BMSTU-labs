"""
Подсчёт верных и ложных детекций и метрик.

При объектной оценке ищется взаимно однозначное сопоставление эталонных и
предсказанных рамок с порогом IoU по убыванию оценки модели.

Дополнительная оценка стульев по количеству:
    TP = min(найдено, на_самом_деле)   верные детекции
    FP = max(найдено − на_самом_деле, 0)   ложные детекции
    FN = max(на_самом_деле − найдено, 0)   пропущенные стулья
Эллипс — по НАЛИЧИЮ на картинке (есть / нет), т.к. посчитать «все» эллипсы на фото нельзя однозначно:
    TP — эллипс есть и найден, FP — найден, а его нет, FN — есть, но не найден, TN — нет и не найден.

Метрики:  precision = TP/(TP+FP),  recall = TP/(TP+FN),  F1 = 2PR/(P+R),
          accuracy (только для эллипса, где есть TN) = (TP+TN)/всего.
"""


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def count_match(found: int, truth: int):
    return min(found, truth), max(found - truth, 0), max(truth - found, 0)


def presence_match(found: int, truth: int):
    """-> (TP, FP, FN, TN) для одной картинки (found и truth — числа; важно только > 0)."""
    f, t = found > 0, truth > 0
    return int(f and t), int(f and not t), int(t and not f), int(not f and not t)


def iou(a, b):
    """Доля пересечения в объединении двух прямоугольников."""
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def matches(detections, truth, threshold=0.5):
    """Метки правильных детекций в порядке убывания оценки."""
    remaining = list(truth)
    flags = []
    for score, box in sorted(detections, key=lambda row: -row[0]):
        overlaps = [iou(box, target) for target in remaining]
        best = max(range(len(overlaps)), key=overlaps.__getitem__, default=None)
        hit = best is not None and overlaps[best] >= threshold
        if hit:
            remaining.pop(best)
        flags.append((score, hit))
    return flags


def average_precision(flags, total):
    """Площадь под интерполированной кривой «точность — полнота»."""
    if not flags or not total:
        return 0.0
    tp = 0
    points = []
    for rank, (_, hit) in enumerate(sorted(flags, key=lambda row: -row[0]), 1):
        tp += hit
        points.append((hit, tp / rank))
    envelope = 0.0
    area = 0.0
    for hit, precision in reversed(points):
        envelope = max(envelope, precision)
        if hit:
            area += envelope / total
    return area
