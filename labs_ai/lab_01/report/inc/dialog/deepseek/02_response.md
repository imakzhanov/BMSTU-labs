Ниже — исправленные контекстные скрипты. Остальные файлы (`common.py`, `wordform_vectors.py`, `lemma_vectors.py`, `requirements.txt`) не менялись. Имена выходных JSON сохранены: `ngram_context_vectors.json` и `syntax_context_vectors.json`.

---

## src/ngram_context_vectors.py

Изменения:
- Сводные векторы слов по корпусу — под ключом `word_vectors` (без разбивки по документам).
- Векторы биграмм считаются по **внешним** соседним леммам вокруг всех вхождений биграммы (исключая сами элементы биграммы), агрегированно по корпусу.
- Пороги PMI и частоты те же, добавлен `--window`.

```python
# src/ngram_context_vectors.py
import argparse
import math
from collections import Counter, defaultdict

from common import read_corpus, tokenize_lemmas, sparse_vector_from_counts, save_json


def corpus_context(tokens, window):
    """Контекст леммы по соседним леммам в окне (агрегированно по корпусу)."""
    ctx = defaultdict(Counter)
    n = len(tokens)
    for i, w in enumerate(tokens):
        left = max(0, i - window)
        right = min(n, i + window + 1)
        for j in range(left, right):
            if j == i:
                continue
            ctx[w][tokens[j]] += 1
    return ctx


def build_idf(ctx_by_unit):
    """IDF по «документам» = единицам (слово или биграмма)."""
    n = len(ctx_by_unit)
    df = Counter()
    for ctx in ctx_by_unit.values():
        df.update(set(ctx))
    return {term: (n / df[term]) for term in df}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--min-bigram-freq", type=int, default=2)
    parser.add_argument("--pmi-threshold", type=float, default=1.0)
    args = parser.parse_args()

    docs = read_corpus(args.input)
    docs_tokens = {key: tokenize_lemmas(text) for key, text in docs.items()}

    # 1) Общий контекст слов по корпусу (не по документам)
    word_ctx = defaultdict(Counter)
    for tokens in docs_tokens.values():
        for w, c in corpus_context(tokens, args.window).items():
            word_ctx[w].update(c)

    # 2) Биграммы и PMI по всему корпусу
    bigram_freq = Counter()
    unigram_freq = Counter()
    total_bigrams = 0
    total_unigrams = 0
    for tokens in docs_tokens.values():
        for i in range(len(tokens) - 1):
            bigram_freq[(tokens[i], tokens[i + 1])] += 1
            total_bigrams += 1
        unigram_freq.update(tokens)
        total_unigrams += len(tokens)

    pmi_scores = {}
    for (w1, w2), f_bg in bigram_freq.items():
        if f_bg < args.min_bigram_freq:
            continue
        p_w1w2 = f_bg / total_bigrams
        p_w1 = unigram_freq[w1] / total_unigrams
        p_w2 = unigram_freq[w2] / total_unigrams
        pmi = math.log(p_w1w2 / (p_w1 * p_w2), 2)
        if pmi >= args.pmi_threshold:
            pmi_scores[f"{w1} {w2}"] = pmi

    # 3) Контекст биграммы: внешние соседние леммы вокруг её вхождений
    bigram_ctx = defaultdict(Counter)
    for tokens in docs_tokens.values():
        n = len(tokens)
        for i in range(n - 1):
            bg_key = f"{tokens[i]} {tokens[i + 1]}"
            if bg_key not in pmi_scores:
                continue
            left = max(0, i - args.window)
            right = min(n, i + 2 + args.window)
            for j in range(left, right):
                # исключаем сами элементы биграммы
                if j == i or j == i + 1:
                    continue
                bigram_ctx[bg_key][tokens[j]] += 1

    # 4) IDF для слов и для биграмм — раздельно
    idf_words = build_idf(word_ctx)
    idf_bigrams = build_idf(bigram_ctx)

    result = {
        "word_vectors": {
            w: {
                "freq": sparse_vector_from_counts(c),
                "tfidf": sparse_vector_from_counts(c, idf_words),
            }
            for w, c in word_ctx.items()
        },
        "bigram_vectors": {
            bg: {
                "pmi": pmi_scores[bg],
                "freq": sparse_vector_from_counts(c),
                "tfidf": sparse_vector_from_counts(c, idf_bigrams),
            }
            for bg, c in bigram_ctx.items()
        },
    }

    out_path = f"{args.output}/ngram_context_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
```

**Схема JSON**

```
{
  "word_vectors": {
    "<лемма>": {
      "freq":  { "<лемма-контекст>": <число вхождений в окне> },
      "tfidf": { "<лемма-контекст>": <freq * IDF(контекст)> }
    }, ...
  },
  "bigram_vectors": {
    "<w1 w2>": {
      "pmi":   <PMI биграммы по корпусу>,
      "freq":  { "<внешняя лемма>": <число вхождений в окне вокруг всех вхождений биграммы> },
      "tfidf": { "<внешняя лемма>": <freq * IDF_биграмм> }
    }, ...
  }
}
```

Координата — вес контекстной леммы (соседней по окну) для данной единицы (слова или биграммы). `word_vectors` — сводные по корпусу; по документам не разбиваются. `bigram_vectors` — контекст биграммы как отдельной единицы, **исключая** сами элементы биграммы. `IDF(term)` = N_units / df(term), где unit — слово (для `word_vectors`) или биграмма (для `bigram_vectors`).

---

## src/syntax_context_vectors.py

Изменения:
- Леммы головы/зависимого берутся из `token.text` через общий `pymorphy3` (`lemmatize_wordform`).
- Для каждой реальной связи — **одна** направленная пара `(head_lemma, rel, child_lemma)` для статистики.
- В контекст головы пишется исходящая связь `->rel:child_lemma`; в контекст зависимого — входящая `<-rel:head_lemma`.
- Связь `ROOT` с самим собой не создаётся.
- Вектор пары строится **по её вхождениям**: считаются связи обоих участников с внешними словами (кроме связи внутри пары).
- Сводные векторы слов по корпусу — в `word_vectors`.

```python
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
```

**Схема JSON**

```
{
  "word_vectors": {
    "<лемма>": {
      "freq":  { "->rel:<зависимое>": <n>,  "<-rel:<голова>": <n> },
      "tfidf": { ... те же ключи, вес = freq * IDF(ключ) ... }
    }, ...
  },
  "selected_pairs": {
    "<голова> || <rel> || <зависимое>": <t-score>
  },
  "pair_vectors": {
    "<голова> || <rel> || <зависимое>": {
      "freq":  { "head_out:<rel>:<лемма>": <n>, "head_in:<rel>:<лемма>": <n>,
                 "child_out:<rel>:<лемма>": <n>, "child_in:<rel>:<лемма>": <n> },
      "tfidf": { ... те же ключи, вес = freq * IDF_пар(ключ) ... }
    }, ...
  }
}
```

Смысл направлений:
- `->rel:X` в `word_vectors` — у данной леммы **исходящая** связь типа `rel` к зависимому `X`.
- `<-rel:Y` — у данной леммы **входящая** связь типа `rel` от головы `Y`.
- В `pair_vectors`:
  - `head_out` / `head_in` — внешние связи головы пары (к своим детям / к своему родителю), **кроме** связи с участником пары;
  - `child_out` / `child_in` — внешние связи зависимого (к своим детям / к своему родителю), **кроме** связи с головой пары.

Координата — вес конкретной направленной связи в контексте единицы. `word_vectors` и `pair_vectors` — сводные по корпусу (не по документам). `IDF(term)` = N_units / df(term), где unit — слово (для `word_vectors`) или пара (для `pair_vectors`). Вектор пары строится **по её собственным вхождениям**: одно и то же словосочетание в разных местах даёт разные внешние соседи, и все они агрегируются; пара с другой головой или другим `rel` — отдельная единица.

---

## Команды запуска (из корня прототипа)

```bash
python src/wordform_vectors.py     --input input --output output
python src/lemma_vectors.py        --input input --output output
python src/ngram_context_vectors.py --input input --output output
python src/syntax_context_vectors.py --input input --output output
```

Выходные JSON:
- `output/wordform_vectors.json`
- `output/lemma_vectors.json`
- `output/ngram_context_vectors.json`
- `output/syntax_context_vectors.json`

---

## Небольшой пример для проверки контекстов

`input/a.txt`:
```
Маленькая кошка громко мяукает. Собака громко лает.
```

`input/b.txt`:
```
Кошка тихо спит. Большая собака громко лает на кошку.
```

Запуск (для маленького корпуса снижаем пороги):

```bash
python src/ngram_context_vectors.py  --input input --output output \
    --min-bigram-freq 1 --pmi-threshold 0.0 --window 2
python src/syntax_context_vectors.py --input input --output output \
    --min-pair-freq 1 --t-threshold -1.0
```

Проверка n‑грамм:

```bash
python - <<'PY'
import json
d = json.load(open('output/ngram_context_vectors.json', encoding='utf-8'))
print("words:", list(d["word_vectors"])[:6])
bg = "кошка мяукать"  # при малом корпусе пары могут отличаться — смотрите ключи
print("bigrams:", list(d["bigram_vectors"])[:6])
for k, v in d["bigram_vectors"].items():
    print(k, "pmi=", round(v["pmi"], 3), "freq=", v["freq"])
PY
```

Ожидаемо: у слова `кошка` в `word_vectors["кошка"]["freq"]` — соседи `маленький`, `мяукать`, `тихо`, `спать` и т.п.; у биграммы в `bigram_vectors["<w1 w2>"]["freq"]` — только **внешние** леммы, без самих `w1`, `w2`.

Проверка синтаксиса:

```bash
python - <<'PY'
import json
d = json.load(open('output/syntax_context_vectors.json', encoding='utf-8'))
print("words:", list(d["word_vectors"])[:6])
print("selected:", d["selected_pairs"])
for pk, pv in d["pair_vectors"].items():
    print(pk, "->", pv["freq"])
PY
```

Ожидаемо:
- `word_vectors["кошка"]["freq"]` содержит исходящие `->nsubj:...`, `->amod:маленький` и входящие `<-nsubj:мяукать`, `<-nsubj:спать` (типы зависимостей зависят от модели spaCy).
- `pair_vectors` для пары с одной головой **различаются** по внешним соседям, если пары встречаются в разных контекстах (например, `кошка || nsubj || мяукать` и `кошка || nsubj || спать` дадут разные `child_out`/`head_out`).
- Связи `ROOT` с самим собой нет: у вершины предложения `word_vectors[root]` не будет ключа `->ROOT:<root>` или `<-ROOT:<root>`.

Если на 14 документах пороги по умолчанию дают пустые `bigram_vectors`/`pair_vectors`, снизьте `--min-bigram-freq`/`--min-pair-freq` до 1 и `--pmi-threshold`/`--t-threshold` до `0.0`/`-1.0` — иначе отбор по статистической мере отсечёт всё редкое.