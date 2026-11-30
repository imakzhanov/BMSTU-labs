# src/syntax_context_vectors.py
import argparse
import math
from collections import Counter, defaultdict

import spacy

from common import read_corpus, lemmatize_wordform, sparse_vector_from_counts, save_json


def build_idf(ctx_by_unit):
    n = len(ctx_by_unit)
    df = Counter()
    for ctx in ctx_by_unit.values():
        df.update(set(ctx))
    return {term: (n / df[term]) for term in df}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-pair-freq", type=int, default=2)
    parser.add_argument("--t-threshold", type=float, default=1.0)
    args = parser.parse_args()

    nlp = spacy.load("ru_core_news_sm")
    docs = read_corpus(args.input)

    # Сводные контексты по корпусу
    word_ctx = defaultdict(Counter)      # head_lemma -> Counter({ "->rel:child": n, "<-rel:head": n })
    pair_freq = Counter()                # (head_lemma, rel, child_lemma) -> n
    # Для векторов пар: соберём "снимки" связей с внешними словами у каждого участника
    # во время одного и того же вхождения пары.
    pair_external = defaultdict(Counter) # (head, rel, child) -> Counter({"actor:side:rel:lemma": n})

    for text in docs.values():
        doc = nlp(text)

        # 1) Одна направленная пара на реальную связь; контексты head и child
        token_lemmas = {}
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            token_lemmas[token.i] = lemmatize_wordform(token.text.lower())

        real_edges = []  # (head_idx, rel, child_idx)
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            if token.head is not token and token.dep_ and token.dep_ != "ROOT":
                h_idx = token.head.i
                c_idx = token.i
                if h_idx not in token_lemmas or c_idx not in token_lemmas:
                    continue
                rel = token.dep_
                real_edges.append((h_idx, rel, c_idx))
                h_lem = token_lemmas[h_idx]
                c_lem = token_lemmas[c_idx]
                # исходящая у головы / входящая у зависимого
                word_ctx[h_lem][f"->{rel}:{c_lem}"] += 1
                word_ctx[c_lem][f"<-{rel}:{h_lem}"] += 1
                pair_freq[(h_lem, rel, c_lem)] += 1

        # 2) Для каждой пары — связи участников с внешними словами (без внутренней связи)
        for h_idx, rel, c_idx in real_edges:
            h_lem = token_lemmas[h_idx]
            c_lem = token_lemmas[c_idx]
            key = (h_lem, rel, c_lem)

            # связи головы с внешними детьми
            head_tok = doc[h_idx]
            for child in head_tok.children:
                if child.i == c_idx:
                    continue
                if child.i not in token_lemmas:
                    continue
                pair_external[key][f"head_out:{child.dep_}:{token_lemmas[child.i]}"] += 1

            # связи головы с её родителем (если это не сама пара и не ROOT-self)
            if head_tok.head is not head_tok and head_tok.dep_ != "ROOT":
                p_idx = head_tok.head.i
                if p_idx != c_idx and p_idx in token_lemmas:
                    pair_external[key][f"head_in:{head_tok.dep_}:{token_lemmas[p_idx]}"] += 1

            # связи зависимого с внешними детьми
            child_tok = doc[c_idx]
            for gc in child_tok.children:
                if gc.i == h_idx:
                    continue
                if gc.i not in token_lemmas:
                    continue
                pair_external[key][f"child_out:{gc.dep_}:{token_lemmas[gc.i]}"] += 1

            # связи зависимого с его родителем (кроме головы пары и ROOT-self)
            if child_tok.head is not child_tok and child_tok.dep_ != "ROOT":
                p_idx = child_tok.head.i
                if p_idx != h_idx and p_idx in token_lemmas:
                    pair_external[key][f"child_in:{child_tok.dep_}:{token_lemmas[p_idx]}"] += 1

    # 3) t-score для пар (голова — зависимое)
    total_pairs = sum(pair_freq.values()) or 1
    head_freq = Counter()
    dep_freq = Counter()
    for (h, rel, c), f in pair_freq.items():
        head_freq[h] += f
        dep_freq[c] += f

    selected = {}
    for (h, rel, c), f_hc in pair_freq.items():
        if f_hc < args.min_pair_freq:
            continue
        p_hc = f_hc / total_pairs
        p_h = head_freq[h] / total_pairs
        p_c = dep_freq[c] / total_pairs
        t = (p_hc - p_h * p_c) / math.sqrt(p_hc / total_pairs)
        if t >= args.t_threshold:
            selected[f"{h} || {rel} || {c}"] = t

    # 4) IDF для слов и для пар — раздельно
    idf_words = build_idf(word_ctx)
    idf_pairs = build_idf(pair_external)

    result = {
        "word_vectors": {
            w: {
                "freq": sparse_vector_from_counts(c),
                "tfidf": sparse_vector_from_counts(c, idf_words),
            }
            for w, c in word_ctx.items()
        },
        "selected_pairs": selected,
        "pair_vectors": {
            pair_key: {
                "freq": sparse_vector_from_counts(pair_external[(h, rel, c)]),
                "tfidf": sparse_vector_from_counts(pair_external[(h, rel, c)], idf_pairs),
            }
            for pair_key, _ in selected.items()
            for (h, rel, c) in [tuple(pair_key.split(" || "))]
        },
    }

    out_path = f"{args.output}/syntax_context_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
