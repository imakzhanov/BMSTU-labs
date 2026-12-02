# -*- coding: utf-8 -*-
"""
Шаг 2. Векторизация документов моделью bge-m3 (плотные эмбеддинги, 1024-мерные).

Читает документы из:
  - тексты/        — исходный корпус (прошлые лабы), помечается split="train";
  - тексты_gen/    — сгенерированные БЯМ,            помечается split="gen".

Для чтения .docx/.odt/.html/.txt переиспользуется извлечение текста из
lab_01/code/Korolev_K5/korolevai.py (get_text_from_file).

Результат кладётся в classification/bge_m3.npz:
  X        — матрица эмбеддингов (n_docs, 1024), float32;
  y        — метки тем (строки);
  names    — имена файлов;
  split    — "train" / "gen".
"""

import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
# Переиспользуем извлечение текста из первой лабы.
sys.path.insert(0, str(ROOT / "lab_01" / "code" / "Korolev_K5"))
from korolevai import get_text_from_file  # noqa: E402

TEXT_EXTS = (".txt", ".docx", ".odt", ".html")
SOURCES = [("тексты", "train"), ("тексты_gen", "gen")]
MODEL_NAME = "BAAI/bge-m3"


def collect_documents():
    """Вернуть списки (текст, тема, имя файла, split) по всем источникам."""
    texts, labels, names, splits = [], [], [], []
    for folder, split in SOURCES:
        base = ROOT / folder
        if not base.exists():
            print(f"Пропуск: нет папки {base}")
            continue
        for topic_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in sorted(topic_dir.iterdir()):
                if f.suffix.lower() not in TEXT_EXTS:
                    continue
                try:
                    text = get_text_from_file(f)
                except Exception as e:
                    print(f"  ошибка чтения {f}: {e}")
                    continue
                if not text.strip():
                    continue
                texts.append(text)
                labels.append(topic_dir.name)
                names.append(f"{folder}/{topic_dir.name}/{f.name}")
                splits.append(split)
    return texts, labels, names, splits


def main() -> None:
    texts, labels, names, splits = collect_documents()
    print(f"Документов собрано: {len(texts)}")
    if not texts:
        print("Нет документов для векторизации.")
        return

    print(f"Загрузка модели {MODEL_NAME} (первый раз — скачивание ~2.3 ГБ)...")
    model = SentenceTransformer(MODEL_NAME)

    print("Считаю эмбеддинги...")
    # normalize_embeddings=True — косинусная близость превращается в скалярное
    # произведение; полезно и для kNN, и для логрега.
    X = model.encode(
        texts,
        batch_size=8,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    out = Path(__file__).resolve().parent / "bge_m3.npz"
    np.savez(
        out,
        X=X,
        y=np.array(labels),
        names=np.array(names),
        split=np.array(splits),
    )
    print(f"Готово: {out}  (X={X.shape})")


if __name__ == "__main__":
    main()
