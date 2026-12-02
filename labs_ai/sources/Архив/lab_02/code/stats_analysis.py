#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка 18 статистических характеристик векторов документов и кластеров.

Скрипт лежит в корневой папке, рядом с папками нейросетей, и не зависит от
того, откуда он запущен: все пути считаются от расположения файла.

Вход (для каждой нейросети из SOURCES):
    <нейросеть>/results/<тема>/
        <тема>.json   - вектор КЛАСТЕРА (имя файла совпадает с именем папки)
        <файл>.json   - векторы документов

    Внутри каждого json четыре раздела: word_forms, lemmas, ngrams,
    dependencies; в каждом "vector" = {признак: частота}.

Выход:
    ./analysis/<нейросеть>/<тема>/<файл>.json     - статистики документа
    ./analysis/<нейросеть>/_cluster_<тема>.json   - статистики кластера
    ./analysis/_summary.json                      - сводка по запуску

Запуск:
    python stats_analysis.py              # результат в ./analysis
    python stats_analysis.py <папка>      # результат в другую папку

Используются только numpy и стандартная библиотека.

--------------------------------------------------------------------------
Как считаются характеристики
--------------------------------------------------------------------------
Для каждого вектора берётся набор значений x_1..x_n - частоты ПРИСУТСТВУЮЩИХ
в нём признаков (n = кардинальность). Это генеральная совокупность значений
вектора, поэтому используются популяционные формулы (ddof = 0).

Общий словарь V раздела темы = объединение признаков всех документов темы и
кластера. Он нужен там, где векторы надо сопоставлять друг с другом
(пропуски, заполненность, корреляции).

 1. mean         среднее арифметическое:   sum(x) / n
 2. median       медиана
 3. mode         мода (при нескольких - наименьшая)
 4. std          стандартное отклонение:   sqrt(m2), ddof = 0
 5. variance     дисперсия:                m2 = sum((x - mean)^2) / n
 6. range        размах:                   max - min
 7. iqr          межквартильный размах:    Q3 - Q1
 8. skewness     асимметрия (Фишера-Пирсона): g1 = m3 / m2^(3/2)
 9. kurtosis     эксцесс (избыточный):     g2 = m4 / m2^2 - 3
10. missing_pct  % пропущенных значений: доля признаков общего словаря V,
                 которых нет в данном векторе:  100 * (|V| - n) / |V|
11. pearson_corr корреляция Пирсона на общем словаре V (нули для
                 отсутствующих признаков). Документ: с вектором своей темы
                 (кластером). Кластер: среднее по парам документов темы.
12. spearman_corr то же, но корреляция Спирмена (Пирсон по средним рангам)
13. cv           коэффициент вариации:     std / mean
14. percentiles  p0, p1, p5, p10, p25, p50, p75, p90, p95, p99, p100
15. gini         коэффициент Джини по значениям x
16. cardinality  кардинальность: число различных признаков в векторе
17. density      заполненность: n / |V| (дополняет missing_pct до 1)
18. entropy      энтропия Шеннона (бит): -sum(p * log2 p), p = x / sum(x)

Служебные поля: count / unique_count (из исходного json), _n_values,
_total_freq, _n_vocab. Имена полей совпадают с теми, что читает median.py.
"""

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


# ==========================================================================
# Настройки
# ==========================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = (
    Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SCRIPT_DIR / "results"
)

SOURCES = ["deepseek", "gigachat", "Korolev_K5", "Qwen_3.7_Plus"]
RESULTS_SUBDIR = "results"
SECTIONS = ["word_forms", "lemmas", "ngrams", "dependencies"]
PERCENTILE_POINTS = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]


# ==========================================================================
# Чтение данных
# ==========================================================================
def load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"  [!] {path}: {e}")
        return None


def split_theme_files(theme_dir: Path):
    """(файл кластера, [файлы документов]); кластер - файл с именем папки."""
    theme_name = theme_dir.name.strip().lower()
    cluster_file = None
    documents = []
    for f in sorted(theme_dir.glob("*.json")):
        if f.stem.strip().lower() == theme_name:
            cluster_file = f
        else:
            documents.append(f)
    return cluster_file, documents


def section_vector(doc: dict, section: str) -> dict:
    return ((doc or {}).get(section) or {}).get("vector") or {}


# ==========================================================================
# Базовые статистики одного вектора
# ==========================================================================
def _clean(x: float, default: float = 0.0) -> float:
    if x is None or math.isnan(x) or math.isinf(x):
        return default
    return float(x)


def shannon_entropy(x: np.ndarray) -> float:
    """H = -sum(p * log2 p), p = x / sum(x)."""
    total = x.sum()
    if x.size == 0 or total <= 0:
        return 0.0
    p = x / total
    p = p[p > 0]
    return _clean(-np.sum(p * np.log2(p)))


def gini_coefficient(x: np.ndarray) -> float:
    """G = (2 * sum(i * x_(i))) / (n * sum(x)) - (n + 1) / n, x по возрастанию."""
    n = x.size
    total = x.sum()
    if n == 0 or total <= 0:
        return 0.0
    xs = np.sort(x)
    i = np.arange(1, n + 1, dtype=float)
    return _clean(2.0 * np.sum(i * xs) / (n * total) - (n + 1.0) / n)


def mode_value(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    vals, freqs = np.unique(x, return_counts=True)
    return float(vals[np.argmax(freqs)])  # argmax -> первое = наименьшее


def central_moments(x: np.ndarray):
    """Возвращает mean, m2, m3, m4 (центральные моменты, ddof = 0)."""
    mean = x.mean()
    d = x - mean
    return mean, np.mean(d ** 2), np.mean(d ** 3), np.mean(d ** 4)


def describe_values(x: np.ndarray) -> dict:
    """Характеристики 1-9, 13-16, 18 по значениям вектора."""
    n = x.size
    if n == 0:
        return {
            "mean": 0.0, "median": 0.0, "mode": 0.0, "std": 0.0,
            "variance": 0.0, "range": 0.0, "iqr": 0.0, "skewness": 0.0,
            "kurtosis": 0.0, "cv": 0.0, "percentiles": {}, "gini": 0.0,
            "cardinality": 0, "entropy": 0.0, "_n_values": 0,
            "_total_freq": 0.0,
        }

    mean, m2, m3, m4 = central_moments(x)
    std = math.sqrt(m2)
    if m2 > 0:
        skew = m3 / (m2 ** 1.5)
        kurt = m4 / (m2 ** 2) - 3.0
    else:  # все значения одинаковы
        skew, kurt = 0.0, 0.0

    pct = np.percentile(x, PERCENTILE_POINTS)  # линейная интерполяция
    q1, q3 = np.percentile(x, [25, 75])

    return {
        "mean": _clean(mean),
        "median": _clean(np.median(x)),
        "mode": mode_value(x),
        "std": _clean(std),
        "variance": _clean(m2),
        "range": _clean(x.max() - x.min()),
        "iqr": _clean(q3 - q1),
        "skewness": _clean(skew),
        "kurtosis": _clean(kurt),
        "cv": _clean(std / mean) if mean != 0 else 0.0,
        "percentiles": {
            f"p{p}": _clean(v) for p, v in zip(PERCENTILE_POINTS, pct)
        },
        "gini": gini_coefficient(x),
        "cardinality": int(n),
        "entropy": shannon_entropy(x),
        "_n_values": int(n),
        "_total_freq": _clean(x.sum()),
    }


# ==========================================================================
# Корреляции на общем словаре
# ==========================================================================
def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 0.0
    da, db = a - a.mean(), b - b.mean()
    denom = math.sqrt(float(np.dot(da, da)) * float(np.dot(db, db)))
    if denom == 0:
        return 0.0
    return _clean(float(np.dot(da, db)) / denom)


def average_ranks(a: np.ndarray) -> np.ndarray:
    """Ранги 1..n; одинаковым значениям - среднее их рангов."""
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(a.size, dtype=float)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman_from_ranks(ra: np.ndarray, rb: np.ndarray) -> float:
    return pearson(ra, rb)


# ==========================================================================
# Обработка раздела темы
# ==========================================================================
def build_dense(vectors, vocab_index):
    """Список разреженных словарей -> плотные строки по общему словарю."""
    dense = []
    for vec in vectors:
        row = np.zeros(len(vocab_index), dtype=float)
        for k, c in vec.items():
            row[vocab_index[k]] = float(c)
        dense.append(row)
    return dense


def stats_for_theme_section(doc_names, doc_vecs, cluster_vec, doc_raw,
                            cluster_raw, section):
    """
    Возвращает ({имя_документа: статистики}, статистики кластера | None).
    """
    vocab = set()
    for v in doc_vecs:
        vocab.update(v.keys())
    if cluster_vec:
        vocab.update(cluster_vec.keys())
    vocab = sorted(vocab)
    n_vocab = len(vocab)
    index = {k: i for i, k in enumerate(vocab)}

    dense_docs = build_dense(doc_vecs, index)
    dense_cluster = (
        build_dense([cluster_vec], index)[0] if cluster_vec else None
    )

    ranks_docs = [average_ranks(r) for r in dense_docs]
    ranks_cluster = (
        average_ranks(dense_cluster) if dense_cluster is not None else None
    )

    def finish(base, vec, raw, pear, spear):
        n = base["_n_values"]
        base["missing_pct"] = (
            _clean(100.0 * (n_vocab - n) / n_vocab) if n_vocab else 0.0
        )
        base["density"] = _clean(n / n_vocab) if n_vocab else 0.0
        base["pearson_corr"] = pear
        base["spearman_corr"] = spear
        base["_n_vocab"] = n_vocab
        base["count"] = int((raw or {}).get("count", 0) or 0)
        base["unique_count"] = int((raw or {}).get("unique_count", 0) or 0)
        return base

    # --- документы: корреляция с кластером темы ---
    doc_stats = {}
    for i, name in enumerate(doc_names):
        base = describe_values(
            np.array(list(doc_vecs[i].values()), dtype=float)
        )
        if dense_cluster is not None:
            pear = pearson(dense_docs[i], dense_cluster)
            spear = spearman_from_ranks(ranks_docs[i], ranks_cluster)
        else:
            pear = spear = 0.0
        doc_stats[name] = finish(base, doc_vecs[i], doc_raw[i], pear, spear)

    # --- кластер: средняя корреляция по парам документов ---
    cluster_stats = None
    if cluster_vec:
        base = describe_values(
            np.array(list(cluster_vec.values()), dtype=float)
        )
        pear_list, spear_list = [], []
        for i, j in combinations(range(len(dense_docs)), 2):
            pear_list.append(pearson(dense_docs[i], dense_docs[j]))
            spear_list.append(
                spearman_from_ranks(ranks_docs[i], ranks_docs[j])
            )
        pear = float(np.mean(pear_list)) if pear_list else 0.0
        spear = float(np.mean(spear_list)) if spear_list else 0.0
        cluster_stats = finish(base, cluster_vec, cluster_raw, pear, spear)

    return doc_stats, cluster_stats


# ==========================================================================
# Обработка темы и нейросети
# ==========================================================================
def process_theme(theme_dir: Path):
    """Возвращает ({файл: {раздел: стат}}, {раздел: стат кластера} | None)."""
    cluster_file, doc_files = split_theme_files(theme_dir)

    docs = []
    for f in doc_files:
        data = load_json(f)
        if data is not None:
            docs.append((f.name, data))
    cluster_data = load_json(cluster_file) if cluster_file else None

    doc_result = {name: {} for name, _ in docs}
    cluster_result = {} if cluster_data is not None else None

    for section in SECTIONS:
        names = [n for n, _ in docs]
        vecs = [section_vector(d, section) for _, d in docs]
        raws = [(d or {}).get(section) or {} for _, d in docs]
        c_vec = section_vector(cluster_data, section) if cluster_data else {}
        c_raw = ((cluster_data or {}).get(section) or {}) if cluster_data else {}

        d_stats, c_stats = stats_for_theme_section(
            names, vecs, c_vec, raws, c_raw, section
        )
        for name in names:
            doc_result[name][section] = d_stats[name]
        if cluster_result is not None and c_stats is not None:
            cluster_result[section] = c_stats

    return doc_result, cluster_result


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)  # папку создаём, если нет
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for src in SOURCES:
        src_dir = SCRIPT_DIR.parents[1] / "lab_01" / "code" / src / RESULTS_SUBDIR
        if not src_dir.exists():
            print(f"[!] Нет папки: {src_dir}")
            summary[src] = {"themes": 0, "docs": 0, "clusters": 0}
            continue

        print(f"\n=== {src} ===")
        src_out = OUT_DIR / src
        themes = docs_n = clusters_n = 0

        for theme_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
            doc_result, cluster_result = process_theme(theme_dir)

            for fname, stats in doc_result.items():
                write_json(src_out / theme_dir.name / fname, stats)
            if cluster_result is not None:
                write_json(src_out / f"_cluster_{theme_dir.name}.json",
                           cluster_result)

            themes += 1
            docs_n += len(doc_result)
            clusters_n += int(cluster_result is not None)
            print(f"  {theme_dir.name}: docs={len(doc_result)}, "
                  f"cluster={'да' if cluster_result is not None else 'НЕТ'}")

        summary[src] = {
            "themes": themes, "docs": docs_n, "clusters": clusters_n,
        }

    write_json(OUT_DIR / "_summary.json", summary)
    print("\n=== Готово ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Результаты: {OUT_DIR}")


if __name__ == "__main__":
    main()
