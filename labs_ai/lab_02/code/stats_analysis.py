"""Вычисление статистических характеристик готовых векторов ЛР1."""

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SECTIONS = ("word_forms", "lemmas", "ngrams", "dependencies")
PERCENTILES = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def describe(values):
    n = len(values)
    result = dict.fromkeys(("mean", "median", "mode", "std", "variance", "range", "iqr",
                            "skewness", "kurtosis", "cv", "gini", "entropy", "_total_freq"), 0.0)
    result.update(cardinality=n, _n_values=n, percentiles={})
    if not n:
        return result

    mean = values.mean()
    total = values.sum()
    centered = values - mean
    variance = np.mean(centered ** 2)
    std = np.sqrt(variance)
    quantiles = np.percentile(values, PERCENTILES)
    pct = {f"p{p}": float(q) for p, q in zip(PERCENTILES, quantiles, strict=True)}
    unique, counts = np.unique(values, return_counts=True)
    weights = values[values > 0] / total if total else np.array([])
    ranks = np.arange(1, n + 1)
    result.update(
        mean=float(mean), median=pct["p50"], mode=float(unique[counts.argmax()]),
        std=float(std), variance=float(variance), range=pct["p100"] - pct["p0"],
        iqr=pct["p75"] - pct["p25"],
        skewness=float(np.mean(centered ** 3) / std ** 3) if std else 0.0,
        kurtosis=float(np.mean(centered ** 4) / variance ** 2 - 3) if variance else 0.0,
        cv=float(std / mean) if mean else 0.0, percentiles=pct,
        gini=float(2 * np.dot(ranks, np.sort(values)) / (n * total) - (n + 1) / n) if total else 0.0,
        entropy=float(-np.dot(weights, np.log2(weights))), _total_freq=float(total),
    )
    return result


def average_ranks(row):
    _, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def correlation_matrix(rows):
    if rows.shape[1] < 2:
        return np.zeros((len(rows), len(rows)))
    centered = rows - rows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms != 0)
    return normalized @ normalized.T


def theme_statistics(records, cluster):
    """Записи документов идут первыми, необязательный вектор темы — последним."""
    doc_count = len(records) - int(cluster)
    results = [{} for _ in records]
    for section in SECTIONS:
        raw = [record[section] for record in records]
        # Нулевой вес равносилен отсутствию признака в разрежённой записи.
        vectors = [
            {feature: value for feature, value in data["vector"].items() if value != 0}
            for data in raw
        ]
        vocab = sorted({feature for vector in vectors for feature in vector})
        index = {feature: i for i, feature in enumerate(vocab)}
        rows = np.zeros((len(vectors), len(vocab)))
        for row, vector in zip(rows, vectors, strict=True):
            for feature, value in vector.items():
                row[index[feature]] = value

        pearson = correlation_matrix(rows)
        spearman = correlation_matrix(np.stack([average_ranks(row) for row in rows]))
        pairs = np.triu_indices(doc_count, k=1)
        for i, (data, vector) in enumerate(zip(raw, vectors, strict=True)):
            stats = describe(np.fromiter(vector.values(), dtype=float))
            density = len(vector) / len(vocab) if vocab else 0.0
            stats.update(
                density=density, missing_pct=100 * (1 - density) if vocab else 0.0,
                _n_vocab=len(vocab), count=int(data.get("count", 0)),
                unique_count=int(data.get("unique_count", 0)),
            )
            for name, matrix in (("pearson_corr", pearson), ("spearman_corr", spearman)):
                if i == doc_count:
                    stats[name] = float(matrix[pairs].mean()) if doc_count > 1 else 0.0
                else:
                    stats[name] = float(matrix[i, -1]) if cluster else 0.0
            results[i][section] = stats
    return results


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "inputs",
                        help="Каталог с папками моделей (<модель>/results/<тема>/)")
    parser.add_argument("output", nargs="?", type=Path, default=HERE / "results",
                        help="Каталог для статистики и _summary.json")
    args = parser.parse_args()
    models = sorted(path for path in args.input.glob("*") if (path / "results").is_dir())
    if not models:
        parser.error(f"в {args.input} не найдено ни одной папки <модель>/results")
    if args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("каталог результатов должен находиться вне каталога входных векторов")

    summary = {}
    for model in models:
        counts = summary[model.name] = {"themes": 0, "docs": 0, "clusters": 0}
        output = args.output / model.name
        for theme in sorted((model / "results").iterdir()):
            if not theme.is_dir():
                continue
            paths = sorted(theme.glob("*.json"))
            if not paths:
                continue
            cluster = next((path for path in paths if path.stem.casefold() == theme.name.casefold()), None)
            if cluster is not None:
                paths.remove(cluster)
                paths.append(cluster)
            records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
            stats = theme_statistics(records, cluster is not None)
            for path, result in zip(paths, stats, strict=True):
                target = output / f"_cluster_{theme.name}.json" if path == cluster else output / theme.name / path.name
                write_json(target, result)
            counts["themes"] += 1
            counts["docs"] += len(paths) - int(cluster is not None)
            counts["clusters"] += int(cluster is not None)
        if not counts["themes"]:
            parser.error(f"в {model / 'results'} нет папок тем с JSON. Проверьте --input или запустите prepare_vectors.py")
        print(f"{model.name}: тем {counts['themes']}, документов {counts['docs']}, кластеров {counts['clusters']}")
    write_json(args.output / "_summary.json", summary)
    print(f"Результаты: {args.output}")


if __name__ == "__main__":
    main()
