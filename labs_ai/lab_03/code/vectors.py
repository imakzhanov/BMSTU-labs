"""Загрузка частотных векторов документов и тем из ЛР2."""

import json
from pathlib import Path

import numpy as np


INPUTS = Path(__file__).resolve().parents[2] / "lab_02" / "code" / "inputs"
AI_NAMES = ("deepseek", "qwen", "gigachat", "korolev-ai")
SECTIONS = {
    "doc_wordforms": "word_forms",
    "doc_lemmas": "lemmas",
    "word_ngrams": "ngrams",
    "word_dependencies": "dependencies",
}
VECTOR_TYPES = tuple(SECTIONS)


def cluster_of(name):
    return name.split("/", 1)[0]


def load_vectors(model, kind, input_dir=INPUTS):
    root = Path(input_dir) / model / "results"
    documents, clusters = {}, {}
    section = SECTIONS[kind]
    for theme in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(theme.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))[section]["vector"]
            if path.stem == theme.name:
                clusters[theme.name] = data
            else:
                documents[f"{theme.name}/{path.name}"] = data
        if theme.name not in clusters:
            raise ValueError(f"В каталоге {theme} нет частотного вектора темы")
    if not documents:
        raise ValueError(f"В {root} нет векторов документов")

    features = sorted({term for rows in (documents, clusters) for row in rows.values() for term in row})
    columns = {term: i for i, term in enumerate(features)}

    def dense(rows):
        matrix = np.zeros((len(rows), len(features)))
        for i, row in enumerate(rows.values()):
            for term, value in row.items():
                matrix[i, columns[term]] = value
        return matrix

    return list(documents), features, dense(documents), list(clusters), dense(clusters)
