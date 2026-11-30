"""2. Векторы документов по леммам: частоты и TF-IDF (pymorphy3)."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from lab_core import (
    add_common_args,
    lemmatize,
    read_corpus,
    save_json,
    sparse_freq,
    tfidf_vectors,
    tokenize,
)


def build_freq(corpus: dict) -> dict:
    """{doc_key: {lemma: count}} — разрежённый вектор частот лемм."""
    return {
        key: sparse_freq(Counter(lemmatize(tokenize(text))))
        for key, text in corpus.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по леммам")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    freq = build_freq(corpus)
    tfidf = tfidf_vectors(freq)

    save_json(freq, out / "lemma_freq.json")
    save_json(tfidf, out / "lemma_tfidf.json")
    print(f"OK: {len(corpus)} документов -> {out}/lemma_freq.json, {out}/lemma_tfidf.json")


if __name__ == "__main__":
    main()
