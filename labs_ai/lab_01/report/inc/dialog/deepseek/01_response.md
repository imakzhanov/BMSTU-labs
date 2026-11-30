Ниже представлен полный прототип для лабораторной работы. Все четыре скрипта используют общий модуль для чтения корпуса, токенизации и лемматизации. Векторы строятся как статистические разрежённые представления (частоты и TF‑IDF), что соответствует требованию.

**Важное замечание о фактическом выполнении:** я не могу запустить код в вашей среде, поэтому не сообщаю об успешных запусках. Все команды и проверки приведены для самостоятельного выполнения.

---

## Дерево файлов

```
prototype/
├── requirements.txt
├── input/                     # сюда положите .txt в UTF-8
├── output/                    # создастся автоматически
└── src/
    ├── __init__.py
    ├── common.py              # общий модуль
    ├── wordform_vectors.py    # скрипт 1
    ├── lemma_vectors.py       # скрипт 2
    ├── ngram_context_vectors.py   # скрипт 3
    └── syntax_context_vectors.py  # скрипт 4
```

---

## requirements.txt

```txt
pymorphy3>=2.0
spacy>=3.7
scikit-learn>=1.4
numpy>=1.26
```

Установка моделей spaCy:

```bash
python -m spacy download ru_core_news_sm
```

Установка библиотек:

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_sm
```

---

## src/common.py

Общий модуль: чтение корпуса, токенизация, лемматизация, сохранение JSON, разрежённое представление.

```python
# src/common.py
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pymorphy3

# Один анализатор на процесс
_MORPH = pymorphy3.MorphAnalyzer()

# Регулярное выражение для русских словоформ (буквы, дефис)
_TOKEN_RE = re.compile(r"[а-яёa-z]+(?:-[а-яёa-z]+)*", re.IGNORECASE)


def read_corpus(input_dir: str) -> Dict[str, str]:
    """
    Читает все .txt файлы из input_dir рекурсивно.
    Ключ — относительный путь от input_dir с расширением .txt.
    """
    root = Path(input_dir)
    docs = {}
    for path in sorted(root.rglob("*.txt")):
        rel = path.relative_to(root).as_posix()
        docs[rel] = path.read_text(encoding="utf-8")
    return docs


def tokenize_wordforms(text: str) -> List[str]:
    """
    Токенизация с сохранением грамматической формы.
    Возвращает словоформы в нижнем регистре.
    """
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def lemmatize_wordform(word: str) -> str:
    """Лемма для одной словоформы (нижний регистр)."""
    return _MORPH.parse(word)[0].normal_form


def tokenize_lemmas(text: str) -> List[str]:
    """
    Токенизация + лемматизация.
    Возвращает список лемм в нижнем регистре.
    """
    return [lemmatize_wordform(w) for w in tokenize_wordforms(text)]


def sparse_vector_from_counts(
    counts: Dict[str, int], idf: Dict[str, float] | None = None
) -> Dict[str, float]:
    """
    Строит разрежённый вектор.
    Если idf передан — умножает частоту на idf (TF‑IDF).
    Координата — вес терма в документе.
    """
    vec = {}
    for term, cnt in counts.items():
        w = float(cnt)
        if idf is not None:
            w *= idf.get(term, 1.0)
        if w != 0.0:
            vec[term] = w
    return vec


def save_json(data, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
```

---

## src/wordform_vectors.py (скрипт 1)

Векторы документов по словоформам: частоты и TF‑IDF.

```python
# src/wordform_vectors.py
import argparse
from collections import Counter

from common import read_corpus, tokenize_wordforms, sparse_vector_from_counts, save_json


def build_idf(docs_tokens):
    n = len(docs_tokens)
    df = Counter()
    for tokens in docs_tokens.values():
        df.update(set(tokens))
    return {term: (n / df[term]) for term in df}  # простой IDF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    docs = read_corpus(args.input)
    docs_tokens = {key: tokenize_wordforms(text) for key, text in docs.items()}

    idf = build_idf(docs_tokens)

    result = {}
    for key, tokens in docs_tokens.items():
        cnt = Counter(tokens)
        result[key] = {
            "freq": sparse_vector_from_counts(cnt),
            "tfidf": sparse_vector_from_counts(cnt, idf),
        }

    out_path = f"{args.output}/wordform_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
```

**Схема JSON:**  
`{ "<относительный_путь.txt>": { "freq": { "<словоформа>": вес }, "tfidf": { "<словоформа>": вес } } }`  
Координата `freq` — количество вхождений словоформы в документе. Координата `tfidf` — частота × IDF (IDF = N / df, где N — число документов, df — число документов, содержащих словоформу).

---

## src/lemma_vectors.py (скрипт 2)

Векторы документов по леммам.

```python
# src/lemma_vectors.py
import argparse
from collections import Counter

from common import read_corpus, tokenize_lemmas, sparse_vector_from_counts, save_json


def build_idf(docs_tokens):
    n = len(docs_tokens)
    df = Counter()
    for tokens in docs_tokens.values():
        df.update(set(tokens))
    return {term: (n / df[term]) for term in df}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    docs = read_corpus(args.input)
    docs_tokens = {key: tokenize_lemmas(text) for key, text in docs.items()}

    idf = build_idf(docs_tokens)

    result = {}
    for key, tokens in docs_tokens.items():
        cnt = Counter(tokens)
        result[key] = {
            "freq": sparse_vector_from_counts(cnt),
            "tfidf": sparse_vector_from_counts(cnt, idf),
        }

    out_path = f"{args.output}/lemma_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
```

**Схема JSON:** та же, что у скрипта 1, но ключи векторов — леммы (`pymorphy3.normal_form`).

---

## src/ngram_context_vectors.py (скрипт 3)

Векторы слов по n‑граммному контексту (окно соседних лемм).  
Выделение неслучайных биграмм: **PMI** с порогом частоты.

```python
# src/ngram_context_vectors.py
import argparse
import math
from collections import Counter, defaultdict

from common import read_corpus, tokenize_lemmas, sparse_vector_from_counts, save_json


def context_vectors(tokens, window=3):
    """Для каждой леммы собирает контекст (соседние леммы в окне)."""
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


def build_idf(ctx_by_doc):
    """IDF по «документам» = словам (контекст слова как документ)."""
    n = len(ctx_by_doc)
    df = Counter()
    for ctx in ctx_by_doc.values():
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

    # 1) Контекстные векторы для всех слов
    ctx_per_doc = {}
    for key, tokens in docs_tokens.items():
        ctx_per_doc[key] = context_vectors(tokens, args.window)

    # 2) Общий IDF по всем словам (слово = документ)
    all_ctx = {}
    for ctx in ctx_per_doc.values():
        for w, c in ctx.items():
            if w not in all_ctx:
                all_ctx[w] = Counter()
            all_ctx[w].update(c)
    idf = build_idf(all_ctx)

    # 3) Биграммы и PMI
    bigram_freq = Counter()
    unigram_freq = Counter()
    total_bigrams = 0
    for tokens in docs_tokens.values():
        for i in range(len(tokens) - 1):
            bg = (tokens[i], tokens[i + 1])
            bigram_freq[bg] += 1
            total_bigrams += 1
        unigram_freq.update(tokens)

    pmi_scores = {}
    for (w1, w2), f_bg in bigram_freq.items():
        if f_bg < args.min_bigram_freq:
            continue
        p_w1w2 = f_bg / total_bigrams
        p_w1 = unigram_freq[w1] / sum(unigram_freq.values())
        p_w2 = unigram_freq[w2] / sum(unigram_freq.values())
        pmi = math.log(p_w1w2 / (p_w1 * p_w2), 2)
        if pmi >= args.pmi_threshold:
            pmi_scores[f"{w1} {w2}"] = pmi

    # 4) Контекстные векторы для выбранных биграмм (как для отдельной единицы)
    phrase_ctx = defaultdict(Counter)
    for tokens in docs_tokens.values():
        for i in range(len(tokens) - 1):
            bg_key = f"{tokens[i]} {tokens[i+1]}"
            if bg_key not in pmi_scores:
                continue
            left = max(0, i - args.window)
            right = min(len(tokens), i + 2 + args.window)
            for j in range(left, right):
                if j == i or j == i + 1:
                    continue
                phrase_ctx[bg_key][tokens[j]] += 1

    idf_phrase = build_idf(phrase_ctx)

    # 5) Сохранение
    result = {
        "word_vectors": {},
        "bigram_vectors": {},
    }
    for key, ctx in ctx_per_doc.items():
        # Для простоты сохраняем контексты всех слов документа
        # (в реальном использовании можно агрегировать по корпусу)
        result["word_vectors"][key] = {
            w: sparse_vector_from_counts(c, idf) for w, c in ctx.items()
        }

    for phrase, ctx in phrase_ctx.items():
        result["bigram_vectors"][phrase] = {
            "freq": sparse_vector_from_counts(ctx),
            "tfidf": sparse_vector_from_counts(ctx, idf_phrase),
        }

    out_path = f"{args.output}/ngram_context_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
```

**Схема JSON:**  
`{ "word_vectors": { "<док>": { "<лемма>": { "<контекстная_лемма>": вес } } }, "bigram_vectors": { "<w1 w2>": { "freq": {...}, "tfidf": {...} } } }`  
Координата `word_vectors` — вес контекстной леммы для данной леммы (TF‑IDF на основе контекста). `bigram_vectors` — частоты/IDF контекста для выбранных по PMI биграмм.

---

## src/syntax_context_vectors.py (скрипт 4)

Векторы слов по синтаксическим зависимостям с использованием spaCy (`ru_core_news_sm`) и pymorphy3 для лемм.  
Отбор неслучайных пар «голова — зависимое» по **t-score** (порог частоты + порог t-score).

```python
# src/syntax_context_vectors.py
import argparse
import math
from collections import Counter, defaultdict

import spacy

from common import read_corpus, lemmatize_wordform, sparse_vector_from_counts, save_json


def build_idf(ctx_by_doc):
    n = len(ctx_by_doc)
    df = Counter()
    for ctx in ctx_by_doc.values():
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

    # 1) Контекст по синтаксическим связям: для каждой леммы — соседи с учётом направления и типа
    ctx_per_doc = {}
    pair_freq = Counter()

    for key, text in docs.items():
        doc = nlp(text)
        ctx = defaultdict(Counter)
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            head_lemma = lemmatize_wordform(token.lemma_.lower())
            # исходящие зависимости: token — голова
            for child in token.children:
                if child.is_space or child.is_punct:
                    continue
                child_lemma = lemmatize_wordform(child.lemma_.lower())
                rel = child.dep_
                ctx[head_lemma][f"->{rel}:{child_lemma}"] += 1
                pair_freq[(head_lemma, f"->{rel}:{child_lemma}")] += 1
            # входящая зависимость: token — зависимое
            if token.head != token and token.dep_ != "ROOT":
                head_lemma2 = lemmatize_wordform(token.head.lemma_.lower())
                rel = token.dep_
                ctx[head_lemma2][f"<-{rel}:{head_lemma}"] += 1
                pair_freq[(head_lemma2, f"<-{rel}:{head_lemma}")] += 1
        ctx_per_doc[key] = ctx

    # 2) t-score для пар «голова — зависимое»
    total_pairs = sum(pair_freq.values())
    head_freq = Counter()
    dep_freq = Counter()
    for (h, d), f in pair_freq.items():
        head_freq[h] += f
        dep_freq[d] += f

    selected = {}
    for (h, d), f_hd in pair_freq.items():
        if f_hd < args.min_pair_freq:
            continue
        p_hd = f_hd / total_pairs
        p_h = head_freq[h] / total_pairs
        p_d = dep_freq[d] / total_pairs
        t = (p_hd - p_h * p_d) / math.sqrt(p_hd / total_pairs)
        if t >= args.t_threshold:
            selected[f"{h} || {d}"] = t

    # 3) Векторы для выбранных пар (контекст пары как единицы)
    pair_ctx = defaultdict(Counter)
    # Упрощённо: контекст пары = контекст головы (можно расширить)
    # Здесь сохраняем для каждой выбранной пары вектор контекста головы с IDF
    all_ctx = {}
    for ctx in ctx_per_doc.values():
        for w, c in ctx.items():
            if w not in all_ctx:
                all_ctx[w] = Counter()
            all_ctx[w].update(c)
    idf = build_idf(all_ctx)

    result = {
        "word_vectors": {},
        "selected_pairs": selected,
        "pair_vectors": {},
    }
    for key, ctx in ctx_per_doc.items():
        result["word_vectors"][key] = {
            w: sparse_vector_from_counts(c, idf) for w, c in ctx.items()
        }

    for pair_key in selected:
        h = pair_key.split(" || ")[0]
        if h in all_ctx:
            result["pair_vectors"][pair_key] = sparse_vector_from_counts(all_ctx[h], idf)

    out_path = f"{args.output}/syntax_context_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
```

**Схема JSON:**  
`{ "word_vectors": { "<док>": { "<лемма>": { "<направление_тип:лемма>": вес } } }, "selected_pairs": { "<голова || направление_тип:зависимое>": t-score }, "pair_vectors": { "<пара>": { "<контекстная_лемма>": вес } } }`  
Координата `word_vectors` — вес синтаксического контекста (с direction/rel) для леммы. `selected_pairs` — отобранные t-score пары. `pair_vectors` — контекстный вектор головы для выбранной пары.

---

## Команды запуска

Из корня `prototype/`:

```bash
python src/wordform_vectors.py --input input --output output
python src/lemma_vectors.py --input input --output output
python src/ngram_context_vectors.py --input input --output output
python src/syntax_context_vectors.py --input input --output output
```

---

## Быстрая проверка на небольшом корпусе

Создайте `input/doc1.txt` и `input/doc2.txt`:

```text
# input/doc1.txt
Кошки ловят мышей. Кошки любят спать.

# input/doc2.txt
Собаки гоняют кошек. Собаки тоже любят спать.
```

После запуска проверьте:

```bash
python -c "import json; d=json.load(open('output/wordform_vectors.json')); print(list(d.keys())[:2]); print(d.get('doc1.txt',{}).get('freq',{}))"
python -c "import json; d=json.load(open('output/lemma_vectors.json')); print(d.get('doc2.txt',{}).get('tfidf',{}))"
python -c "import json; d=json.load(open('output/ngram_context_vectors.json')); print(list(d.get('bigram_vectors',{}).keys())[:5])"
python -c "import json; d=json.load(open('output/syntax_context_vectors.json')); print(list(d.get('selected_pairs',{}).keys())[:5])"
```

Каждая команда должна вывести непустые структуры при достаточном размере корпуса. Если корпус слишком мал, пороги (`--min-bigram-freq`, `--pmi-threshold`, `--min-pair-freq`, `--t-threshold`) можно понизить.