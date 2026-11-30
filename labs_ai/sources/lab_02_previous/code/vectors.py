"""
Загрузка векторов документов из lab_02/data/lab_01/<нейросеть>/results/.

Каждая нейросеть в лабе 1 (deepseek, qwen, gigachat, korolev-ai) для каждого
документа уже посчитала вектор и сохранила его как разреженный словарь
{"термин": вес, ...} — в двух вариантах: doc_wordforms.json (по словоформам)
и doc_lemmas.json (по леммам, через pymorphy3). В двух остальных файлах
поле document_vectors содержит счётчики биграмм или синтаксических связей
для отдельных документов. Разреженные словари переводятся
в плотную матрицу [документы × термины] над общим для всех документов набором
признаков (объединение всех терминов; там, где термина в документе нет, вес — 0).

Кластер документа не строится заново — тема уже задана в самом датасете
(имя подпапки в «тексты»), она читается прямо из ключа словаря:
"Анамнез/анамнез_01.docx" -> кластер "Анамнез".
"""

import json
from pathlib import Path

import numpy as np

LAB01_DATA = Path(__file__).resolve().parents[1] / "data" / "lab_01"

AI_NAMES = ["deepseek", "qwen", "gigachat", "korolev-ai"]
DOCUMENT_TFIDF_TYPES = ("doc_wordforms", "doc_lemmas")
VECTOR_TYPES = (*DOCUMENT_TFIDF_TYPES, "word_ngrams", "word_dependencies")


def load_doc_vectors(ai_name: str, vector_type: str, data_dir: Path = LAB01_DATA):
    """-> (doc_names, features, X). X — np.ndarray [документы × термины],
    восстановленная из разреженных словарей результатов ЛР1."""
    path = data_dir / ai_name / "results" / f"{vector_type}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл входных векторов: {path}")
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    if vector_type not in DOCUMENT_TFIDF_TYPES:
        if "document_vectors" not in raw:
            raise ValueError(f"В {path} отсутствует document_vectors.")
        raw = raw["document_vectors"]

    doc_names = sorted(raw)
    features = sorted({term for vec in raw.values() for term in vec})
    index = {term: j for j, term in enumerate(features)}

    X = np.zeros((len(doc_names), len(features)))
    for i, name in enumerate(doc_names):
        for term, weight in raw[name].items():
            X[i, index[term]] = weight
    return doc_names, features, X


def cluster_of(doc_name: str) -> str:
    """Кластер документа = имя подпапки — тема уже задана в датасете, не вычисляется."""
    return doc_name.split("/")[0]


def build_cluster_vectors(doc_names: list[str], X, *, sum_vectors: bool = False):
    """-> (cluster_names, C), C — np.ndarray [кластеры × термины], строки — центроиды
    (среднее векторов документов) или суммы частот при sum_vectors=True."""
    labels = np.array([cluster_of(n) for n in doc_names])
    cluster_names = sorted(set(labels))
    aggregate = np.sum if sum_vectors else np.mean
    C = np.vstack([aggregate(X[labels == c], axis=0) for c in cluster_names])
    return cluster_names, C
