"""
Наборы признаков для классификации (всего 9):
    4 нейросети × {doc_wordforms, doc_lemmas}  — векторы документов из лабы 1  +  bge-m3.

Обучающая выборка — 50 документов датасета «тексты» (класс = тема = имя подпапки).
Тестовая выборка — новые тексты из code/generated/<Тема>/*.txt.
Векторизаторы ЛР1 обучаются на обучающей части каждого разбиения.
Для внешнего теста словарь и IDF рассчитываются по всем исходным документам.
"""

import importlib.util
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GENERATED_DIR = os.path.join(HERE, "generated")
BGE = "bge-m3"

AI_NAMES = ("deepseek", "qwen", "gigachat", "korolev-ai")
SECTIONS = {"doc_wordforms": "word_forms", "doc_lemmas": "lemmas"}
INPUTS = Path(ROOT) / "lab_02" / "code" / "inputs"
TOKENIZER_MODULES = {"deepseek": "common", "qwen": "common", "gigachat": "lab_core", "korolev-ai": "utils"}


def feature_sets() -> list:
    """Имена 9 наборов: 'deepseek/doc_wordforms', ..., 'bge-m3'."""
    return [f"{ai}/{vt}" for ai in AI_NAMES for vt in SECTIONS] + [BGE]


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


@lru_cache(maxsize=None)
def _tokenizer(ai):
    module = TOKENIZER_MODULES[ai]
    path = Path(ROOT) / "lab_01" / "code" / ai / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"lab01_{ai.replace('-', '_')}_{module}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tokens(ai, kind, text):
    mod = _tokenizer(ai)
    lemmas = kind == "doc_lemmas"
    if ai == "deepseek":
        return mod.tokenize_lemmas(text) if lemmas else mod.tokenize_wordforms(text)
    words = mod.tokenize(text)
    if ai == "qwen":
        return mod.lemmatize_tokens(words) if lemmas else [word.lower() for word in words]
    words = mod.lemmatize(words) if lemmas else words
    if ai == "korolev-ai":
        return mod.re.findall(r"(?u)\b\w\w+\b", " ".join(words).lower())
    return words


@lru_cache(maxsize=None)
def frequency_rows(ai, kind):
    results = INPUTS / ai / "results"
    rows = {}
    for path in sorted(results.glob("*/*.json")):
        if path.stem != path.parent.name:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows[f"{path.parent.name}/{path.name}"] = data[SECTIONS[kind]]["vector"]
    if not rows:
        raise ValueError(f"В {results} нет векторов документов")
    return rows


def weights(ai, kind, train_texts, new_texts):
    saved = frequency_rows(ai, kind)
    names = sorted(train_texts) + sorted(new_texts)
    rows = []
    for name in names:
        key = str(Path(name).with_suffix(".json")).replace("\\", "/")
        if name in new_texts and key not in saved:
            rows.append(Counter(tokens(ai, kind, new_texts[name])))
        else:
            rows.append(saved[key])

    n = len(train_texts)
    vocabulary = sorted({term for row in rows[:n] for term in row})
    columns = {term: j for j, term in enumerate(vocabulary)}
    matrix = np.zeros((len(rows), len(vocabulary)))
    for output, counts in zip(matrix, rows, strict=True):
        for term, value in counts.items():
            if term in columns:
                output[columns[term]] = value
    if ai == "korolev-ai":
        transformer = TfidfTransformer().fit(matrix[:n])
        return transformer.transform(matrix).toarray()

    frequency = np.count_nonzero(matrix[:n], axis=0)
    if ai == "deepseek":
        return matrix * (n / frequency)
    size = np.maximum(1, [sum(row.values()) for row in rows])
    idf = np.log(n / frequency) if ai == "qwen" else 1 + np.log((n + 1) / (frequency + 1))
    return (matrix / size[:, None]) * idf


def train_set(name: str, train_texts: dict, embed=None):
    """Исходные векторы 50 документов. -> (doc_names, X)."""
    if name == BGE:
        vecs = embed(train_texts)
        names = sorted(train_texts)
        return names, np.vstack([vecs[n] for n in names])
    ai, vt = name.split("/")
    return sorted(train_texts), weights(ai, vt, train_texts, {})


def train_test_set(name: str, train_texts: dict, new_texts: dict, embed=None):
    """Для внешнего теста: -> (train_names, X_train, test_names, X_test) в общем пространстве признаков."""
    tr, te = sorted(train_texts), sorted(new_texts)
    if set(tr).intersection(te):
        raise ValueError("Имена документов в обучающей и тестовой частях пересекаются")
    if name == BGE:
        vecs = embed({**train_texts, **new_texts})
        return tr, np.vstack([vecs[n] for n in tr]), te, np.vstack([vecs[n] for n in te])
    ai, vt = name.split("/")
    M = weights(ai, vt, train_texts, new_texts)
    return tr, M[:len(tr)], te, M[len(tr):]
