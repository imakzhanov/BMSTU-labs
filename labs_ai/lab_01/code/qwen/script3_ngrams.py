"""
Скрипт 3: Векторы слов по n-граммному контексту.
Контекст — соседние леммы в окне. Неслучайные словосочетания
выделяются по PMI с порогом частоты. Для каждого словосочетания
также строится вектор контекста.
"""
import argparse
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from common import process_documents, save_json


def compute_pmi(count_xy: int, count_x: int, count_y: int, total: int) -> float:
    """PMI = log2( P(x,y) / (P(x) * P(y)) )."""
    if count_xy == 0 or count_x == 0 or count_y == 0 or total == 0:
        return 0.0
    p_xy = count_xy / total
    p_x = count_x / total
    p_y = count_y / total
    return math.log2(p_xy / (p_x * p_y))


def extract_collocations(
    documents: Dict[str, Dict],
    window_size: int,
    min_freq: int,
    min_pmi: float,
) -> List[Tuple[str, str]]:
    """Неслучайные биграммы в окне по PMI."""
    word_freq: Counter = Counter()
    pair_freq: Counter = Counter()
    total_pairs = 0

    for doc_data in documents.values():
        lemmas = doc_data["lemmas"]
        for w in lemmas:
            word_freq[w] += 1
        for i, w in enumerate(lemmas):
            for j in range(i + 1, min(i + window_size + 1, len(lemmas))):
                pair = (w, lemmas[j])  # порядок важен для ключа
                pair_freq[pair] += 1
                total_pairs += 1

    collocations: List[Tuple[str, str]] = []
    for (w1, w2), cnt in pair_freq.items():
        if cnt < min_freq:
            continue
        pmi = compute_pmi(cnt, word_freq[w1], word_freq[w2], total_pairs)
        if pmi >= min_pmi:
            collocations.append((w1, w2))
    return collocations


def build_context_vectors(
    documents: Dict[str, Dict],
    collocations: List[Tuple[str, str]],
    window_size: int,
) -> Dict[str, Dict[str, int]]:
    """Векторы контекста для слов и словосочетаний."""
    coll_keys = {f"{w1}_{w2}" for w1, w2 in collocations}

    word_vectors: Dict[str, Counter] = defaultdict(Counter)
    coll_vectors: Dict[str, Counter] = defaultdict(Counter)

    for doc_data in documents.values():
        lemmas = doc_data["lemmas"]
        n = len(lemmas)

        # Контекст отдельных слов
        for i, w in enumerate(lemmas):
            for j in range(max(0, i - window_size), min(n, i + window_size + 1)):
                if i != j:
                    word_vectors[w][lemmas[j]] += 1

        # Контекст словосочетаний
        for i in range(n - 1):
            key = f"{lemmas[i]}_{lemmas[i+1]}"
            if key in coll_keys:
                for j in range(max(0, i - window_size), i):
                    coll_vectors[key][lemmas[j]] += 1
                for j in range(i + 2, min(n, i + 2 + window_size)):
                    coll_vectors[key][lemmas[j]] += 1

    result: Dict[str, Dict[str, int]] = {}
    for w, ctx in word_vectors.items():
        result[w] = dict(ctx)
    for key, ctx in coll_vectors.items():
        result[key] = dict(ctx)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы слов по n-граммному контексту")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--min-pmi", type=float, default=1.0)
    args = parser.parse_args()

    documents = process_documents(args.input)
    collocations = extract_collocations(
        documents, args.window, args.min_freq, args.min_pmi
    )
    vectors = build_context_vectors(documents, collocations, args.window)

    save_json(vectors, f"{args.output}/ngrams_vectors.json")
    print(f"Скрипт 3 готов: словосочетаний {len(collocations)}")


if __name__ == "__main__":
    main()
