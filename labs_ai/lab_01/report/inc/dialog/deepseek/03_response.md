Исправление: отобранные биграммы попадают в `bigram_vectors` всегда — даже если внешний контекст пуст, с `freq={}` и `tfidf={}`. Причина была в том, что словарь строился циклом `for bg, c in bigram_ctx.items()`, а `bigram_ctx` содержит только биграммы с хотя бы одним внешним соседом. Теперь итерируем по `pmi_scores` и подставляем пустой `Counter` при отсутствии контекста.

Имя JSON (`ngram_context_vectors.json`) и команды запуска не менялись.

---

## src/ngram_context_vectors.py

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

    # 5) Отобранные биграммы попадают в результат всегда,
    #    даже при пустом внешнем контексте (freq={} / tfidf={}).
    bigram_vectors = {}
    for bg_key, pmi in pmi_scores.items():
        c = bigram_ctx.get(bg_key, Counter())
        bigram_vectors[bg_key] = {
            "pmi": pmi,
            "freq": sparse_vector_from_counts(c),
            "tfidf": sparse_vector_from_counts(c, idf_bigrams),
        }

    result = {
        "word_vectors": {
            w: {
                "freq": sparse_vector_from_counts(c),
                "tfidf": sparse_vector_from_counts(c, idf_words),
            }
            for w, c in word_ctx.items()
        },
        "bigram_vectors": bigram_vectors,
    }

    out_path = f"{args.output}/ngram_context_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
```

---

## Команды запуска (из корня прототипа)

```bash
python src/wordform_vectors.py      --input input --output output
python src/lemma_vectors.py         --input input --output output
python src/ngram_context_vectors.py --input input --output output
python src/syntax_context_vectors.py --input input --output output
```

Выходные JSON (без изменений):
- `output/wordform_vectors.json`
- `output/lemma_vectors.json`
- `output/ngram_context_vectors.json`
- `output/syntax_context_vectors.json`

---

## Проверка на случае с пустым внешним контекстом

`input/a.txt`: `кошка спит`
`input/b.txt`: `собака лает`

```bash
python src/ngram_context_vectors.py --input input --output output \
    --min-bigram-freq 1 --pmi-threshold 0 --window 3
```

Ожидаемо в `output/ngram_context_vectors.json`:

```json
{
  "word_vectors": {
    "кошка":  {"freq": {"спит": 1}, "tfidf": {"спит": <IDF_слов>}},
    "спит":   {"freq": {"кошка": 1}, "tfidf": {"кошка": <IDF_слов>}},
    "собака": {"freq": {"лает": 1},  "tfidf": {"лает": <IDF_слов>}},
    "лает":   {"freq": {"собака": 1}, "tfidf": {"собака": <IDF_слов>}}
  },
  "bigram_vectors": {
    "кошка спит":   {"pmi": <число ≥ 0>, "freq": {}, "tfidf": {}},
    "собака лает":  {"pmi": <число ≥ 0>, "freq": {}, "tfidf": {}}
  }
}
```

`bigram_vectors` теперь непуст: обе биграммы проходят `--min-bigram-freq 1` и `--pmi-threshold 0`, но каждая встречается в предложении всего из двух слов, поэтому внешних соседей вне биграммы нет — `freq={}` и `tfidf={}`, как и требовалось. Значения `pmi` будут конечны, так как `total_bigrams`, `total_unigrams` и частоты не нулевые.