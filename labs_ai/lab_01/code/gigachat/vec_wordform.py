"""1. Векторы документов по словоформам: частоты и TF-IDF."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from lab_core import (
    add_common_args,
    read_corpus,
    save_json,
    sparse_freq,
    tfidf_vectors,
    tokenize,
)


def build_freq(corpus: dict) -> dict:
    """{doc_key: {wordform: count}} — разрежённый вектор частот словоформ."""
    return {key: sparse_freq(Counter(tokenize(text))) for key, text in corpus.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по словоформам")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    freq = build_freq(corpus)
    tfidf = tfidf_vectors(freq)

    save_json(freq, out / "wordform_freq.json")
    save_json(tfidf, out / "wordform_tfidf.json")
    print(f"OK: {len(corpus)} документов -> {out}/wordform_freq.json, {out}/wordform_tfidf.json")


if __name__ == "__main__":
    main()
