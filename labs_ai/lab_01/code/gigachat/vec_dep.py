"""4. Векторы слов по синтаксическим зависимостям + PMI (spaCy + pymorphy3).

Контракт read_corpus(Path) -> dict[str, str] (как у скриптов первого этапа).
Единый порядок тройки во всех вызовах: (голова, тип, зависимое).
Итоговый ключ: «голова_тип_зависимое» — одинаков в dep_pmi.json и dep_pair_ctx.json.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import pymorphy3
import spacy

from lab_core import add_common_args, read_corpus, save_json

MIN_FREQ = 2

# порядок тройки: (голова, тип, зависимое) — единственный во всех вызовах
HEAD = 0
REL = 1
DEP = 2


def load_nlp() -> spacy.Language:
    return spacy.load("ru_core_news_md", disable=["ner", "lemmatizer", "textcat"])


_morph = pymorphy3.MorphAnalyzer(lang="ru")


def lemma_of(token_text: str) -> str:
    try:
        return _morph.parse(token_text.lower())[0].normal_form
    except Exception:
        return token_text.lower()


def key_of(head: str, rel: str, dep: str) -> str:
    """голова_тип_зависимое — единственный формат ключа."""
    return f"{head}_{rel}_{dep}"


def collect_dep(corpus: dict, nlp) -> tuple:
    """Рёбра (голова -> зависимое) — одно множество для частот и PMI.
    Маргиналы головы и зависимого считаются отдельно по рёбрам.
    Тройка в edge_counts: (голова, тип, зависимое) — порядок HEAD, REL, DEP.
    """
    edge_counts: Counter = Counter()
    head_counts: Counter = Counter()
    dep_counts: Counter = Counter()

    for text in corpus.values():
        doc = nlp(text)
        for sent in doc.sents:
            lemmas = [lemma_of(t.text) for t in sent]
            heads = [t.head.i - sent.start for t in sent]
            deprels = [t.dep_ for t in sent]
            for i in range(len(sent)):
                h = heads[i]
                if h == i:
                    continue
                hl, dl = lemmas[h], lemmas[i]
                rel = deprels[i]
                edge_counts[(hl, rel, dl)] += 1
                head_counts[hl] += 1
                dep_counts[dl] += 1

    total_edges = sum(edge_counts.values()) or 1
    return edge_counts, head_counts, dep_counts, total_edges


def pmi_dep(edge_counts: Counter, head_counts: Counter, dep_counts: Counter,
            total_edges: int) -> dict:
    out: dict = {}
    for (h, rel, d), c in edge_counts.items():
        if c < MIN_FREQ:
            continue
        p_xyz = c / total_edges
        p_h = head_counts[h] / total_edges
        p_d = dep_counts[d] / total_edges
        if p_h > 0 and p_d > 0 and p_xyz > 0:
            out[(h, rel, d)] = math.log2(p_xyz / (p_h * p_d))
    return out


def pair_external_context(corpus: dict, nlp, selected_keys: set) -> dict:
    """Внешний контекст пары по фактическим вхождениям; пустой {} при отсутствии.

    Ключ — «голова_тип_зависимое». Внешние связи: рёбра предложения, где
    участник — голова или зависимое, кроме самого ребра пары. Полные контексты
    отдельных слов не суммируются.
    """
    vec: defaultdict = defaultdict(Counter)

    for text in corpus.values():
        doc = nlp(text)
        for sent in doc.sents:
            lemmas = [lemma_of(t.text) for t in sent]
            heads = [t.head.i - sent.start for t in sent]
            deprels = [t.dep_ for t in sent]

            edges = []
            for i in range(len(sent)):
                h = heads[i]
                if h == i:
                    continue
                edges.append((h, i, deprels[i], lemmas[h], lemmas[i]))

            for (h_idx, d_idx, rel, h_lemma, d_lemma) in edges:
                key = key_of(h_lemma, rel, d_lemma)
                if key not in selected_keys:
                    continue
                for (h2, d2, rel2, hl2, dl2) in edges:
                    if (h2, d2, rel2) == (h_idx, d_idx, rel):
                        continue
                    if h2 == h_idx:
                        vec[key][f">|{rel2}|{dl2}"] += 1
                    if d2 == h_idx:
                        vec[key][f"<|{rel2}|{hl2}"] += 1
                    if h2 == d_idx:
                        vec[key][f">|{rel2}|{dl2}"] += 1
                    if d2 == d_idx:
                        vec[key][f"<|{rel2}|{hl2}"] += 1

    return {k: dict(vec.get(k, {})) for k in selected_keys}


def word_dep_context(corpus: dict, nlp) -> dict:
    vec: defaultdict = defaultdict(Counter)
    for text in corpus.values():
        doc = nlp(text)
        for sent in doc.sents:
            lemmas = [lemma_of(t.text) for t in sent]
            heads = [t.head.i - sent.start for t in sent]
            deprels = [t.dep_ for t in sent]
            for i in range(len(sent)):
                h = heads[i]
                if h == i:
                    continue
                hl, dl = lemmas[h], lemmas[i]
                rel = deprels[i]
                vec[hl][f">|{rel}|{dl}"] += 1
                vec[dl][f"<|{rel}|{hl}"] += 1
    return {k: dict(v) for k, v in vec.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы слов по синтаксическим зависимостям")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))          # dict[str, str] — тот же контракт
    out = Path(args.output)
    nlp = load_nlp()

    edge_counts, head_counts, dep_counts, total_edges = collect_dep(corpus, nlp)
    pmi_scores = pmi_dep(edge_counts, head_counts, dep_counts, total_edges)

    selected = sorted(
        (k for k, v in pmi_scores.items() if v > 0),
        key=lambda k: pmi_scores[k],
        reverse=True,
    )
    selected_keys = {key_of(*k) for k in selected}

    pair_ctx = pair_external_context(corpus, nlp, selected_keys)

    save_json(word_dep_context(corpus, nlp), out / "dep_word_ctx.json")
    save_json(pair_ctx, out / "dep_pair_ctx.json")
    save_json(
        {"pmi": {key_of(*k): v for k, v in pmi_scores.items() if v > 0},
         "selected": [key_of(*k) for k in selected]},
        out / "dep_pmi.json",
    )

    assert set(pair_ctx.keys()) == selected_keys, \
        "dep: selected != ключи dep_pair_ctx.json"
    print(f"OK: {len(selected)} пар -> {out}/dep_*.json")


if __name__ == "__main__":
    main()
