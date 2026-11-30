"""
Наборы признаков для классификации (всего 9):
    4 нейросети × {doc_wordforms, doc_lemmas}  — векторы документов из лабы 1  +  bge-m3.

Обучающая выборка — 50 документов датасета «тексты» (класс = тема = имя подпапки).
Тестовая выборка — новые тексты из code/generated/<Тема>/*.txt.
Векторизаторы ЛР1 обучаются на обучающей части каждого разбиения.
Для внешнего теста словарь и IDF рассчитываются по всем исходным документам.
"""

import importlib.util
import os
import sys
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "lab_02", "code"))

from vectors import AI_NAMES, DOCUMENT_TFIDF_TYPES, LAB01_DATA, load_doc_vectors  # noqa: E402

sys.path.insert(0, str(LAB01_DATA))

GENERATED_DIR = os.path.join(HERE, "generated")
BGE = "bge-m3"

# (модуль, функция) векторизации в лабе 1 у каждой нейросети — имена разные, т.к. писали разные ИИ
BUILDERS = {
    "deepseek":   {"doc_wordforms": ("doc_wordforms", "build_doc_wordforms"),
                   "doc_lemmas":   ("doc_lemmas", "build_doc_lemmas")},
    "qwen":       {"doc_wordforms": ("doc_wordforms", "build"),
                   "doc_lemmas":   ("doc_lemmas", "build")},
    "gigachat":   {"doc_wordforms": ("doc_wordforms", "vectorize_doc_wordforms"),
                   "doc_lemmas":   ("doc_lemmas", "vectorize_doc_lemmas")},
    "korolev-ai": {"doc_wordforms": ("doc_wordforms", "get_wordforms_vectors"),
                   "doc_lemmas":   ("doc_lemmas", "get_lemmas_vectors")},
}


def feature_sets() -> list:
    """Имена 9 наборов: 'deepseek/doc_wordforms', ..., 'bge-m3'."""
    return [f"{ai}/{vt}" for ai in AI_NAMES for vt in DOCUMENT_TFIDF_TYPES] + [BGE]


def read_generated() -> dict:
    """{'Тема/файл.txt': текст} из lab_05/code/generated/<Тема>/*.txt (UTF-8 или cp1251)."""
    texts = {}
    if not os.path.isdir(GENERATED_DIR):
        return texts
    for topic in sorted(os.listdir(GENERATED_DIR)):
        d = os.path.join(GENERATED_DIR, topic)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".txt"):
                continue
            raw = open(os.path.join(d, fn), "rb").read()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1251")
            if text.strip():
                texts[f"{topic}/{fn}"] = text
    return texts


def to_matrix(raw, names, reference):
    features = sorted({term for name in reference for term in raw.get(name, {})})
    index = {t: j for j, t in enumerate(features)}
    X = np.zeros((len(names), len(features)))
    for i, n in enumerate(names):
        for term, weight in raw.get(n, {}).items():
            if term in index:
                X[i, index[term]] = weight
    return X


@lru_cache(maxsize=None)
def _load_module(ai: str, module: str):
    path = LAB01_DATA / ai / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"lab01_{ai.replace('-', '_')}_{module}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vectorize(ai: str, vector_type: str, texts: dict, reference) -> dict:
    """Применяем выбранный векторизатор ЛР1 со словарём обучающей части."""
    module, func = BUILDERS[ai][vector_type]
    return getattr(_load_module(ai, module), func)(texts, reference=reference)


def train_set(name: str, train_texts: dict, embed=None):
    """Исходные векторы 50 документов. -> (doc_names, X)."""
    if name == BGE:
        vecs = embed(train_texts)
        names = sorted(train_texts)
        return names, np.vstack([vecs[n] for n in names])
    ai, vt = name.split("/")
    names, _, X = load_doc_vectors(ai, vt)
    return names, X


def train_test_set(name: str, train_texts: dict, new_texts: dict, embed=None):
    """Для внешнего теста: -> (train_names, X_train, test_names, X_test) в общем пространстве признаков."""
    tr, te = sorted(train_texts), sorted(new_texts)
    if set(tr).intersection(te):
        raise ValueError("Имена документов в обучающей и тестовой частях пересекаются")
    if name == BGE:
        vecs = embed({**train_texts, **new_texts})
        return tr, np.vstack([vecs[n] for n in tr]), te, np.vstack([vecs[n] for n in te])
    ai, vt = name.split("/")
    raw = vectorize(ai, vt, {**train_texts, **new_texts}, set(tr))
    M = to_matrix(raw, tr + te, tr)
    return tr, M[:len(tr)], te, M[len(tr):]
