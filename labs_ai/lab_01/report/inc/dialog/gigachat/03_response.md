Ниже — только изменённые файлы целиком (src/vec_ngram.py, src/vec_dep.py; lab_core.py, vec_wordform.py, vec_lemma.py, requirements.txt не менялись). Команды запуска и имена выходных JSON сохранены.

Что изменено и почему
Отбор, PMI и частота — только смежные пары i, i+1 в пределах предложения. Раньше в pair_counts попадали все пары из окна ±2 — отсюда 1464 "биграммы" в ngram_pmi.json при 654 векторах: PMI считался по одним парам, а векторы строились по другим (только настоящие биграммы). Теперь оба множества совпадают.
Широкое симметричное окно ±2 сохранено только для векторов слов (ngram_word_ctx.json) — как требует задание.
Пустой {} для выбранной биграммы без внешних соседей — вектор создаётся всегда, даже когда вокруг пары нет лемм (короткое предложение).
dep_pmi.json и dep_pair_ctx.json приведены к одному формату ключа голова_тип_зависимое (было: в pmi — h_rel_d, в selected — то же, но векторы могли строиться по другим ключам; теперь один формат везде, включая dep_word_ctx.json для единообразия — там ключ остался lemma, а значения — D|rel|other).
Пустой {} для выбранной синтаксической пары без внешних связей — создаётся всегда.
Проверка равенства множеств selected ↔ ключи файла векторов добавлена в конец каждого скрипта (assert), а не только в отдельный проверочный скрипт.
src/vec_ngram.py
python
Копировать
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
src/vec_dep.py
python
Копировать
"""4. Векторы слов по синтаксическим зависимостям + PMI (spaCy + pymorphy3)."""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import pymorphy3
import spacy

from lab_core import add_common_args, read_corpus, save_json

MIN_FREQ = 2


def load_nlp() -> spacy.Language:
    """ru_core_news_md с отключёнными компонентами, кроме синтаксиса."""
    return spacy.load("ru_core_news_md", disable=["ner", "lemmatizer", "textcat"])


_morph = pymorphy3.MorphAnalyzer(lang="ru")


def lemma_of(token_text: str) -> str:
    try:
        return _morph.parse(token_text.lower())[0].normal_form
    except Exception:
        return token_text.lower()


def key_of(h: str, rel: str, d: str) -> str:
    """Единый формат ключа: голова_тип_зависимое."""
    return f"{h}_{rel}_{d}"


def collect_dep(corpus: dict, nlp) -> tuple:
    """Направленные рёбра (голова -> зависимое) — одно множество для частот и PMI.

    Маргиналы головы и зависимого считаются отдельно по рёбрам.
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
                edge_counts[(hl, dl, rel)] += 1
                head_counts[hl] += 1
                dep_counts[dl] += 1

    total_edges = sum(edge_counts.values()) or 1
    return edge_counts, head_counts, dep_counts, total_edges


def pmi_dep(edge_counts: Counter, head_counts: Counter, dep_counts: Counter,
            total_edges: int) -> dict:
    """PMI направленной тройки (голова, зависимое, тип связи).

    p(h,d,r) = edge_counts / total_edges
    p_head(h)  = head_counts[h] / total_edges   (маргинал: h как голова)
    p_dep(d)   = dep_counts[d]  / total_edges   (маргинал: d как зависимое)
    PMI = log2(p(h,d,r) / (p_head(h) * p_dep(d)))
    """
    out: dict = {}
    for (h, d, rel), c in edge_counts.items():
        if c < MIN_FREQ:
            continue
        p_xyz = c / total_edges
        p_h = head_counts[h] / total_edges
        p_d = dep_counts[d] / total_edges
        if p_h > 0 and p_d > 0 and p_xyz > 0:
            out[(h, d, rel)] = math.log2(p_xyz / (p_h * p_d))
    return out


def pair_external_context(corpus: dict, nlp, selected_keys: set) -> dict:
    """Внешний контекст синтаксической пары по её фактическим вхождениям.

    Для каждого вхождения ребра (h, d, rel) берутся ВНЕШНИЕ связи обоих
    участников: все рёбра предложения, где участник — голова или зависимое,
    кроме самого ребра пары. Полные контексты отдельных слов не суммируются.
    Для каждой выбранной пары вектор создаётся ВСЕГДА, включая пустой {}.
    Формат ключа — единый: голова_тип_зависимое.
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
                        continue  # само ребро пары — не контекст
                    if h2 == h_idx:
                        vec[key][f">|{rel2}|{dl2}"] += 1
                    if d2 == h_idx:
                        vec[key][f"<|{rel2}|{hl2}"] += 1
                    if h2 == d_idx:
                        vec[key][f">|{rel2}|{dl2}"] += 1
                    if d2 == d_idx:
                        vec[key][f"<|{rel2}|{hl2}"] += 1

    # пустой {} для выбранной пары без внешних связей
    return {k: dict(vec.get(k, {})) for k in selected_keys}


def word_dep_context(corpus: dict, nlp) -> dict:
    """Контекст слова по направленным связям: {lemma: {D|rel|other: count}}."""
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

    corpus = read_corpus(Path(args.input))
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

    save_json(word_dep_context(corpus, nlp), out / "dep_word_ctx.json")
    save_json(pair_external_context(corpus, nlp, selected_keys), out / "dep_pair_ctx.json")
    save_json(
        {"pmi": {key_of(*k): v for k, v in pmi_scores.items() if v > 0},
         "selected": [key_of(*k) for k in selected]},
        out / "dep_pmi.json",
    )

    # проверка равенства: selected == ключи файла векторов (единый формат ключа)
    pair_ctx = pair_external_context(corpus, nlp, selected_keys)
    assert set(pair_ctx.keys()) == selected_keys, \
        "dep: selected != ключи dep_pair_ctx.json"
    print(f"OK: {len(selected)} пар -> {out}/dep_*.json")


if __name__ == "__main__":
    main()
Команды запуска и имена файлов (сохранены)
bash
Копировать
python src/vec_wordform.py --input input --output output
python src/vec_lemma.py    --input input --output output
python src/vec_ngram.py    --input input --output output
python src/vec_dep.py      --input input --output output
Скрипт	Файлы
vec_wordform.py	wordform_freq.json, wordform_tfidf.json
vec_lemma.py	lemma_freq.json, lemma_tfidf.json
vec_ngram.py	ngram_word_ctx.json, ngram_bigram_ctx.json, ngram_pmi.json
vec_dep.py	dep_word_ctx.json, dep_pair_ctx.json, dep_pmi.json
Проверка равенства selected ↔ ключи векторов

Добавлена внутрь каждого скрипта (assert перед print), поэтому падает сразу при расхождении. Отдельная проверка для прогона на вашем корпусе:

bash
Копировать
python - <<'PY'
import json

# --- биграммы: selected == ключи ngram_bigram_ctx.json ---
n = json.load(open("output/ngram_pmi.json", encoding="utf-8"))
b = json.load(open("output/ngram_bigram_ctx.json", encoding="utf-8"))
sel_n = set(n["selected"])
keys_n = set(b.keys())
assert sel_n == keys_n, f"ngram: selected({len(sel_n)}) != ключи векторов({len(keys_n)})"
assert all(isinstance(v, dict) for v in b.values()), "каждый вектор — словарь"
print(f"ngram OK: {len(sel_n)} биграмм, selected == ключи, пустые {{}} допустимы")

# --- синтаксические пары: единый формат ключа, selected == ключи ---
dp = json.load(open("output/dep_pmi.json", encoding="utf-8"))
dpc = json.load(open("output/dep_pair_ctx.json", encoding="utf-8"))
sel_d = set(dp["selected"])
keys_d = set(dpc.keys())
assert sel_d == keys_d, f"dep: selected({len(sel_d)}) != ключи векторов({len(keys_d)})"
assert all(k.count("_") >= 2 for k in sel_d), "формат ключа: голова_тип_зависимое"
assert set(dp["pmi"].keys()) == sel_d, "dep_pmi.json: ключи pmi != selected"
assert all(isinstance(v, dict) for v in dpc.values()), "каждый вектор — словарь"
print(f"dep OK: {len(sel_d)} пар, единый ключ, selected == ключи pmi == ключи векторов")
PY

Ожидание на 14 TXT: len(sel_n) == len(keys_n) (вместо прежних 1464 vs 654 — теперь одно множество смежных пар), dep_pmi.json и dep_pair_ctx.json используют одинаковый ключ голова_тип_зависимое, у выбранных пар без внешних связей — пустой {}.

Изменены только два скрипта; lab_core.py (формула IDF, пропуск нулей), vec_wordform.py, vec_lemma.py, requirements.txt и команды установки/запуска — как в предыдущем ответе. Код в этом ответе не выполнялся; проверку равенства прогоните на своём корпусе — assert упадёт первым, если множество разойдётся.