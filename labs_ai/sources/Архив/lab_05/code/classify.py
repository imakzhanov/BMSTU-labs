# -*- coding: utf-8 -*-
"""
Шаг 3. Классификация документов по темам тремя методами (вариант 1):
    - логистическая регрессия (LogisticRegression);
    - k-ближайших соседей (KNeighborsClassifier);
    - дерево решений (DecisionTreeClassifier).

Сравниваются ДВА представления документа:
    1) «старое» — разрежённые частотные векторы лемм из прошлых лабораторных
       (lab_01/code/Korolev_K5/results/<тема>/<файл>.json, поле lemmas.vector);
    2) bge-m3 — плотные эмбеддинги из lab_05/code/bge_m3.npz (шаг 2).

Режим оценки:
    - если есть сгенерированные документы (split="gen") — обучаемся на исходном
      корпусе, тестируемся на сгенерированном (train->gen);
    - плюс всегда считается стратифицированная 5-fold кросс-валидация на
      исходном корпусе (устойчивая метрика на малой выборке).

Выводятся accuracy и macro-F1, печатается classification_report, матрицы
ошибок сохраняются в lab_05/code/results/cm_*.png.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import pymorphy3

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREV_LAB_RESULTS = ROOT / "lab_01" / "code" / "Korolev_K5" / "results"
GEN_DIR = ROOT / "тексты_gen"

_morph = pymorphy3.MorphAnalyzer()


def _classifiers():
    """Три классификатора варианта. Свежие экземпляры на каждый вызов."""
    return {
        "Логистическая регрессия": LogisticRegression(max_iter=2000, C=10.0),
        "k ближайших соседей": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        "Дерево решений": DecisionTreeClassifier(random_state=42),
    }


# ---------- Представление 1: разрежённые векторы лемм из прошлых лаб ----------

def _tokenize(text):
    return re.findall(r"\b[а-яё]+(?:-[а-яё]+)*\b", text.lower())


def _lemma_counts(text):
    """Словарь {лемма: частота} лёгким способом (без spacy)."""
    counts = Counter()
    for w in _tokenize(text):
        counts[_morph.parse(w)[0].normal_form] += 1
    return dict(counts)


def load_sparse_train():
    """Леммы-векторы исходного корпуса из JSON прошлых лаб."""
    dicts, labels, names = [], [], []
    for topic_dir in sorted(p for p in PREV_LAB_RESULTS.iterdir() if p.is_dir()):
        topic = topic_dir.name
        for jf in sorted(topic_dir.glob("*.json")):
            # Пропускаем агрегат темы (<Тема>.json) и служебные файлы.
            if jf.stem == topic or jf.stem.startswith("_"):
                continue
            data = json.loads(jf.read_text(encoding="utf-8"))
            vec = data.get("lemmas", {}).get("vector", {})
            if not vec:
                continue
            dicts.append(vec)
            labels.append(topic)
            names.append(jf.stem)
    return dicts, labels, names


def load_sparse_gen():
    """Леммы-векторы сгенерированных документов (считаем на лету)."""
    dicts, labels, names = [], [], []
    if not GEN_DIR.exists():
        return dicts, labels, names
    sys.path.insert(0, str(ROOT / "lab_01" / "code" / "Korolev_K5"))
    from korolevai import get_text_from_file
    for topic_dir in sorted(p for p in GEN_DIR.iterdir() if p.is_dir()):
        for f in sorted(topic_dir.iterdir()):
            if f.suffix.lower() not in (".txt", ".docx", ".odt", ".html"):
                continue
            try:
                text = get_text_from_file(f)
            except Exception:
                continue
            if not text.strip():
                continue
            dicts.append(_lemma_counts(text))
            labels.append(topic_dir.name)
            names.append(f.name)
    return dicts, labels, names


def build_sparse():
    """Матрицы признаков (train, gen) по общему словарю лемм, L2-нормированные."""
    d_tr, y_tr, _ = load_sparse_train()
    d_gen, y_gen, _ = load_sparse_gen()
    dv = DictVectorizer(sparse=True)
    X_tr = dv.fit_transform(d_tr)
    X_tr = normalize(X_tr)  # частоты -> единичная длина, чтобы длина текста не доминировала
    X_gen = None
    if d_gen:
        X_gen = normalize(dv.transform(d_gen))
    return X_tr, np.array(y_tr), X_gen, np.array(y_gen) if d_gen else None


# ---------- Представление 2: bge-m3 ----------

def build_dense():
    npz = HERE / "bge_m3.npz"
    if not npz.exists():
        return None
    data = np.load(npz, allow_pickle=True)
    X, y, split = data["X"], data["y"], data["split"]
    tr = split == "train"
    gen = split == "gen"
    X_gen = X[gen] if gen.any() else None
    y_gen = y[gen] if gen.any() else None
    return X[tr], y[tr], X_gen, y_gen


# ---------- Оценка ----------

def plot_cm(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истина")
    ax.set_title(title, fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(repr_name, X_tr, y_tr, X_gen, y_gen):
    print("\n" + "=" * 70)
    print(f"ПРЕДСТАВЛЕНИЕ: {repr_name}   (train={X_tr.shape[0]} док., "
          f"признаков={X_tr.shape[1]})")
    print("=" * 70)
    labels = sorted(set(y_tr))
    n_splits = min(5, min(Counter(y_tr).values()))  # не больше, чем в самом малом классе

    for name, clf in _classifiers().items():
        print(f"\n--- {name} ---")
        # Кросс-валидация на исходном корпусе.
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            y_cv = cross_val_predict(clf, X_tr, y_tr, cv=skf)
            acc = accuracy_score(y_tr, y_cv)
            f1 = f1_score(y_tr, y_cv, average="macro")
            print(f"CV({n_splits}-fold):  accuracy={acc:.3f}  macro-F1={f1:.3f}")
            tag = repr_name.split()[0].lower()
            plot_cm(y_tr, y_cv, labels, f"{repr_name} — {name} (CV)",
                    RESULTS / f"cm_{tag}_{name.split()[0].lower()}_cv.png")

        # Тест на сгенерированном наборе, если он есть.
        if X_gen is not None and X_gen.shape[0] > 0:
            clf2 = _classifiers()[name]
            clf2.fit(X_tr, y_tr)
            y_pred = clf2.predict(X_gen)
            acc = accuracy_score(y_gen, y_pred)
            f1 = f1_score(y_gen, y_pred, average="macro")
            print(f"train->gen:    accuracy={acc:.3f}  macro-F1={f1:.3f}")
            plot_cm(y_gen, y_pred, labels, f"{repr_name} — {name} (train->gen)",
                    RESULTS / f"cm_{repr_name.split()[0].lower()}_{name.split()[0].lower()}_gen.png")
            print(classification_report(y_gen, y_pred, labels=labels,
                                        zero_division=0, digits=3))


def main():
    RESULTS.mkdir(exist_ok=True)
    print("Загрузка представления 1 (разрежённые векторы лемм из прошлых лаб)...")
    sparse = build_sparse()
    evaluate("Разрежённые леммы (прошлые лабы)", *sparse)

    print("\nЗагрузка представления 2 (bge-m3)...")
    dense = build_dense()
    if dense is None:
        print("Файл bge_m3.npz не найден — сначала запусти embed_bge_m3.py")
    else:
        evaluate("bge-m3 (плотные эмбеддинги)", *dense)

    print("\nМатрицы ошибок сохранены в", RESULTS)


if __name__ == "__main__":
    main()
