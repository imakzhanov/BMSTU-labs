"""3. Векторы слов по n-граммному контексту + PMI для смежных биграмм."""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from lab_core import (
    add_common_args,
    lemmatize_sentences,
    read_corpus,
    save_json,
    sent_tokenize,
)

WINDOW = 2          # окно контекста в леммах влево/вправо (только для векторов слов)
MIN_FREQ = 2        # порог частоты биграммы-кандидата


def collect_sentences(corpus: dict) -> list:
    """Леммные предложения — единственный источник и для PMI, и для векторов."""
    sentences: list = []
    for text in corpus.values():
        sentences.extend(lemmatize_sentences(sent_tokenize(text)))
    return sentences


def collect_bigrams(sentences: list) -> tuple:
    """Только смежные пары (i, i+1) в пределах предложения.

    Одно и то же множество для:
      - частот (bigram_counts),
      - PMI (pair_counts, w_counts, n_counts, total_pairs),
      - отбора (selected).
    """
    pair_counts: Counter = Counter()   # {(w, nb): count} — только смежные
    w_counts: Counter = Counter()      # маргинал: w как первый элемент пары
    n_counts: Counter = Counter()      # маргинал: nb как второй элемент пары

    for sent in sentences:
        n = len(sent)
        for i in range(n - 1):          # только i и i+1, не окно
            w, nb = sent[i], sent[i + 1]
            pair_counts[(w, nb)] += 1
            w_counts[w] += 1
            n_counts[nb] += 1

    total_pairs = sum(pair_counts.values()) or 1
    return pair_counts, w_counts, n_counts, total_pairs


def pmi_bigram(pair_counts: Counter, w_counts: Counter, n_counts: Counter,
               total_pairs: int) -> dict:
    """PMI по смежным парам (одно множество с частотами и отбором).

    p(x,y) = pair_counts[x,y] / total_pairs
    p(x)   = w_counts[x]      / total_pairs
    p(y)   = n_counts[y]      / total_pairs
    PMI    = log2(p(x,y) / (p(x) * p(y)))
    """
    out: dict = {}
    for (w, nb), c in pair_counts.items():
        if c < MIN_FREQ:
            continue
        p_xy = c / total_pairs
        p_x = w_counts[w] / total_pairs
        p_y = n_counts[nb] / total_pairs
        if p_x > 0 and p_y > 0 and p_xy > 0:
            out[(w, nb)] = math.log2(p_xy / (p_x * p_y))
    return out


def word_context(sentences: list) -> dict:
    """Контекст слова: широкое симметричное окно ±2 (не смежные пары)."""
    vec: defaultdict = defaultdict(Counter)
    for sent in sentences:
        n = len(sent)
        for i, w in enumerate(sent):
            left = max(0, i - WINDOW)
            right = min(n, i + WINDOW + 1)
            for j in range(left, right):
                if j == i:
                    continue
                vec[w][sent[j]] += 1
    return {k: dict(v) for k, v in vec.items()}


def bigram_context(sentences: list, selected: list) -> dict:
    """Внешний контекст биграммы по её фактическим вхождениям.

    Окно ВОКРУГ ПАРЫ: леммы до w1 и после w2, внутренние позиции не входят.
    Для каждой выбранной биграммы вектор создаётся ВСЕГДА, включая пустой {},
    когда внешних соседей нет (короткое предложение).
    """
    vec: defaultdict = defaultdict(Counter)
    selected_set = set(selected)

    for sent in sentences:
        n = len(sent)
        for i in range(n - 1):
            pair = (sent[i], sent[i + 1])
            if pair not in selected_set:
                continue
            key = f"{pair[0]}_{pair[1]}"
            # окно слева от пары
            for k in range(max(0, i - WINDOW), i):
                vec[key][sent[k]] += 1
            # окно справа от пары
            for k in range(i + 2, min(n, i + 2 + WINDOW)):
                vec[key][sent[k]] += 1

    # пустой {} для выбранной биграммы без внешних соседей
    return {f"{p[0]}_{p[1]}": dict(vec.get(f"{p[0]}_{p[1]}", {})) for p in selected}


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы слов по n-граммному контексту")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    sentences = collect_sentences(corpus)
    pair_counts, w_counts, n_counts, total_pairs = collect_bigrams(sentences)
    pmi_scores = pmi_bigram(pair_counts, w_counts, n_counts, total_pairs)

    # отбор: только смежные пары, PMI > 0, частота >= MIN_FREQ — то же множество
    selected = sorted(
        (bg for bg, c in pair_counts.items() if c >= MIN_FREQ and pmi_scores.get(bg, float("-inf")) > 0),
        key=lambda b: pmi_scores[b],
        reverse=True,
    )

    word_ctx = word_context(sentences)
    bigram_ctx = bigram_context(sentences, selected)

    save_json(word_ctx, out / "ngram_word_ctx.json")
    save_json(bigram_ctx, out / "ngram_bigram_ctx.json")
    save_json(
        {"pmi": {f"{k[0]}_{k[1]}": v for k, v in pmi_scores.items() if v > 0},
         "selected": [f"{k[0]}_{k[1]}" for k in selected]},
        out / "ngram_pmi.json",
    )

    # проверка равенства: selected == ключи файла векторов
    assert set(bigram_ctx.keys()) == set(f"{p[0]}_{p[1]}" for p in selected), \
        "ngram: selected != ключи ngram_bigram_ctx.json"
    print(f"OK: {len(sentences)} предложений, {len(selected)} биграмм -> {out}/ngram_*.json")


if __name__ == "__main__":
    main()
