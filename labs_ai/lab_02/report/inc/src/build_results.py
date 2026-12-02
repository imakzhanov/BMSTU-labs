"""Сформировать иллюстрации и строки таблиц из JSON в lab_02/code/results."""

import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORT = Path(__file__).resolve().parents[2]
KINDS = {
    "word_forms": "Словоформы",
    "lemmas": "Леммы",
    "ngrams": "Биграммы",
    "dependencies": "Зависимости",
}
SUMMARY_FIELDS = ("cardinality", "density", "entropy", "gini", "pearson_corr", "spearman_corr")
EXAMPLE_FIELDS = {
    "mean": "Среднее арифметическое",
    "median": "Медиана",
    "mode": "Мода",
    "std": "Стандартное отклонение",
    "variance": "Дисперсия",
    "range": "Размах",
    "iqr": "Межквартильный размах",
    "skewness": "Коэффициент асимметрии",
    "kurtosis": "Коэффициент эксцесса",
    "missing_pct": r"Отсутствующие признаки, \%",
    "pearson_corr": "Коэффициент Пирсона",
    "spearman_corr": "Коэффициент Спирмена",
    "cv": "Коэффициент вариации",
    "gini": "Коэффициент Джини",
    "cardinality": "Кардинальность",
    "density": "Заполненность",
    "entropy": "Энтропия Шеннона, бит",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def values(records, kind, field):
    return [record[kind][field] for record in records]


def tex_number(x):
    return f"{x:.3f}".rstrip("0").rstrip(".").replace(".", ",")


def write_rows(name, rows):
    path = REPORT / "inc" / "data" / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    row_end = r" \\" + "\n"
    body = "".join(" & ".join(row) + row_end for row in rows)
    macro = rf"\newcommand{{\LabTwo{name.capitalize()}Rows}}{{%"
    path.write_text(f"{macro}\n{body}}}\n", encoding="utf-8")


def box_style(color):
    return {
        "patch_artist": True,
        "boxprops": {"facecolor": color, "edgecolor": "#304052", "linewidth": 0.9},
        "medianprops": {"color": "#181818", "linewidth": 1.3},
        "flierprops": {"marker": ".", "markersize": 3, "markeredgecolor": "#465666"},
    }


def save_figure(fig, name):
    fig.savefig(REPORT / "inc" / "images" / name, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    output = REPORT.parent / "code" / "results"
    docs, clusters = [], []
    model_names = {"deepseek": "Дипсик", "gigachat": "Гигачат", "korolev-ai": "Королёв-ИИ", "qwen": "Цяньвэнь"}
    by_model = {}
    summary = read_json(output / "_summary.json")
    for model, counts in sorted(summary.items()):
        root = output / model
        doc_paths = sorted(root.glob("*/*.json"))
        cluster_paths = sorted(root.glob("_cluster_*.json"))
        if len(doc_paths) != counts["docs"] or len(cluster_paths) != counts["clusters"]:
            raise ValueError(f"{model}: результаты не совпадают со сводкой")
        by_model[model] = [read_json(path) for path in doc_paths]
        docs.extend(by_model[model])
        clusters.extend(read_json(path) for path in cluster_paths)

    write_rows("coverage", [(model_names[model], str(count["docs"]), str(count["clusters"]))
                            for model, count in sorted(summary.items())])
    write_rows("realizations", [
        (model_names[model], *(tex_number(median(values(records, "lemmas", field)))
                               for field in ("cardinality", "density", "entropy", "pearson_corr", "spearman_corr")))
        for model, records in by_model.items()
    ])
    topic_rows = []
    for path in sorted((output / "korolev-ai").glob("_cluster_*.json")):
        stats = read_json(path)["lemmas"]
        topic_rows.append((path.stem.removeprefix("_cluster_"),
                           *(tex_number(stats[field]) for field in ("cardinality", "pearson_corr", "spearman_corr"))))
    write_rows("topics", topic_rows)

    for name, records in (("documents", docs), ("clusters", clusters)):
        write_rows(name, [
            [label, *(tex_number(median(values(records, kind, field))) for field in SUMMARY_FIELDS)]
            for kind, label in KINDS.items()
        ])

    example = read_json(output / "deepseek" / "Анамнез" / "анамнез_01.json")["word_forms"]
    cluster = read_json(output / "deepseek" / "_cluster_Анамнез.json")["word_forms"]
    write_rows("example", [(label, tex_number(example[field]), tex_number(cluster[field]))
                           for field, label in EXAMPLE_FIELDS.items()])
    quantiles = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)
    write_rows("percentiles", [(label, *(tex_number(record["percentiles"][f"p{p}"]) for p in quantiles))
                               for label, record in (("Документ", example), ("Кластер", cluster))])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 3.35), layout="constrained")
    for ax, field, label in zip(axes, ("density", "entropy"), ("Заполненность", "Энтропия, бит"), strict=True):
        ax.boxplot([values(docs, kind, field) for kind in KINDS], **box_style("#b4d4e8"))
        ax.set_xticks(range(1, 5), KINDS.values(), rotation=22, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.28)
    save_figure(fig, "distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(7.65, 3.65), sharey=True, layout="constrained")
    for ax, records, title in zip(axes, (docs, clusters), ("Документ и вектор темы", "Пары документов внутри темы"), strict=True):
        for field, tag, offset, color in (
            ("pearson_corr", "Пирсон", -0.16, "#b4d4e8"),
            ("spearman_corr", "Спирмен", 0.16, "#f2cc9c"),
        ):
            boxes = ax.boxplot(
                [values(records, kind, field) for kind in KINDS],
                positions=[i + offset for i in range(1, 5)], widths=0.28,
                manage_ticks=False, **box_style(color),
            )
            boxes["boxes"][0].set_label(tag)
        ax.set_title(title)
        ax.set_xticks(range(1, 5), KINDS.values(), rotation=22, ha="right")
        ax.set_xlim(0.55, 4.45)
        ax.axhline(0, linewidth=0.7, color="#6b6b6b")
        ax.grid(axis="y", alpha=0.28)
    axes[0].set_ylabel("Коэффициент корреляции")
    axes[1].legend(loc="upper right", fontsize=8)
    save_figure(fig, "correlations.png")


if __name__ == "__main__":
    main()
