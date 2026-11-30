# Обновлённый прототип

## Дерево файлов

```
project/
├── requirements.txt
├── src/
│   ├── common.py
│   ├── script1_wordforms.py
│   ├── script2_lemmas.py
│   ├── script3_ngrams.py
│   └── script4_syntax.py
```

## Изменённые файлы

### src/common.py

Добавлены: `save_json` (с автосозданием папки), `lemmatize_word` (для одного слова), `get_morph` (кэш анализатора).

```python
"""
Общий модуль: чтение корпуса, токенизация, лемматизация, сохранение JSON.
"""
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Any

import pymorphy3


# Кэш морфологического анализатора (создание дорогое)
_morph_cache: Dict[str, pymorphy3.MorphAnalyzer] = {}


def get_morph() -> pymorphy3.MorphAnalyzer:
    """Возвращает кэшированный экземпляр pymorphy3.MorphAnalyzer."""
    if "ru" not in _morph_cache:
        _morph_cache["ru"] = pymorphy3.MorphAnalyzer()
    return _morph_cache["ru"]


def lemmatize_word(word: str) -> str:
    """Лемматизация одного слова через pymorphy3. Регистр входа не важен."""
    morph = get_morph()
    lowered = word.lower()
    parsed = morph.parse(lowered)
    if parsed:
        return parsed[0].normal_form
    return lowered


def read_corpus(input_dir: str) -> List[Tuple[str, str]]:
    """
    Читает все .txt файлы из указанной директории (рекурсивно).
    Возвращает список (относительный_путь_с_расширением, содержимое).
    """
    input_path = Path(input_dir)
    documents = []
    for txt_file in sorted(input_path.rglob("*.txt")):
        rel_path = txt_file.relative_to(input_path)
        with open(txt_file, "r", encoding="utf-8") as f:
            content = f.read()
        documents.append((str(rel_path), content))
    return documents


def tokenize(text: str) -> List[str]:
    """Простая токенизация: последовательности русских букв."""
    return re.findall(r"[а-яА-ЯёЁ]+", text)


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Лемматизация списка токенов."""
    return [lemmatize_word(t) for t in tokens]


def process_documents(input_dir: str) -> Dict[str, Dict[str, List[str]]]:
    """
    Полная обработка корпуса: чтение, токенизация, лемматизация.
    Ключ — относительный путь файла с исходным расширением.
    """
    documents = read_corpus(input_dir)
    processed: Dict[str, Dict[str, List[str]]] = {}
    for doc_key, content in documents:
        tokens = tokenize(content)
        lemmas = lemmatize_tokens(tokens)
        processed[doc_key] = {"tokens": tokens, "lemmas": lemmas, "raw": content}
    return processed


def save_json(data: Any, output_path: str) -> None:
    """
    Сохраняет данные в JSON (UTF-8), автоматически создавая все
    родительские папки, если их нет.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
```

### src/script1_wordforms.py

Использует `save_json`; из TF-IDF удаляются координаты с нулевым весом.

```python
"""
Скрипт 1: Векторы документов по словоформам (частоты и TF-IDF).
Словоформы приводятся к нижнему регистру, грамматическая форма сохраняется.
"""
import argparse
import math
from collections import Counter
from typing import Dict

from common import process_documents, save_json


def compute_tf_idf(documents: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    """TF-IDF по словоформам. Координаты с нулевым весом опускаются."""
    df: Counter = Counter()
    total_docs = len(documents)

    for doc_data in documents.values():
        for term in set(doc_data["tokens"]):
            df[term] += 1

    tfidf_vectors: Dict[str, Dict[str, float]] = {}
    for doc_key, doc_data in documents.items():
        tokens = doc_data["tokens"]
        term_freq = Counter(tokens)
        total_terms = len(tokens) or 1
        tfidf: Dict[str, float] = {}
        for term, freq in term_freq.items():
            tf = freq / total_terms
            idf = math.log(total_docs / df[term])
            value = tf * idf
            if value > 0.0:
                tfidf[term] = value
        tfidf_vectors[doc_key] = tfidf
    return tfidf_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по словоформам")
    parser.add_argument("--input", required=True, help="Папка с .txt файлами")
    parser.add_argument("--output", required=True, help="Папка для результата")
    args = parser.parse_args()

    documents = process_documents(args.input)
    # Приведение словоформ к нижнему регистру
    for doc_data in documents.values():
        doc_data["tokens"] = [t.lower() for t in doc_data["tokens"]]

    freq_vectors: Dict[str, Dict[str, int]] = {}
    for doc_key, doc_data in documents.items():
        freq_vectors[doc_key] = dict(Counter(doc_data["tokens"]))

    tfidf_vectors = compute_tf_idf(documents)

    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for doc_key in documents.keys():
        result[doc_key] = {
            "freq": freq_vectors[doc_key],
            "tfidf": tfidf_vectors[doc_key],
        }

    save_json(result, f"{args.output}/wordforms_vectors.json")
    print(f"Скрипт 1 готов: {args.output}/wordforms_vectors.json")


if __name__ == "__main__":
    main()
```

### src/script2_lemmas.py

Аналогичные правки: `save_json`, пропуск нулевых TF-IDF.

```python
"""
Скрипт 2: Векторы документов по леммам (частоты и TF-IDF).
Лемматизация через pymorphy3.
"""
import argparse
import math
from collections import Counter
from typing import Dict

from common import process_documents, save_json


def compute_tf_idf(documents: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    """TF-IDF по леммам. Нулевые веса опускаются."""
    df: Counter = Counter()
    total_docs = len(documents)
    for doc_data in documents.values():
        for term in set(doc_data["lemmas"]):
            df[term] += 1

    tfidf_vectors: Dict[str, Dict[str, float]] = {}
    for doc_key, doc_data in documents.items():
        lemmas = doc_data["lemmas"]
        term_freq = Counter(lemmas)
        total_terms = len(lemmas) or 1
        tfidf: Dict[str, float] = {}
        for term, freq in term_freq.items():
            tf = freq / total_terms
            idf = math.log(total_docs / df[term])
            value = tf * idf
            if value > 0.0:
                tfidf[term] = value
        tfidf_vectors[doc_key] = tfidf
    return tfidf_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по леммам")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    documents = process_documents(args.input)

    freq_vectors: Dict[str, Dict[str, int]] = {}
    for doc_key, doc_data in documents.items():
        freq_vectors[doc_key] = dict(Counter(doc_data["lemmas"]))

    tfidf_vectors = compute_tf_idf(documents)

    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for doc_key in documents.keys():
        result[doc_key] = {
            "freq": freq_vectors[doc_key],
            "tfidf": tfidf_vectors[doc_key],
        }

    save_json(result, f"{args.output}/lemmas_vectors.json")
    print(f"Скрипт 2 готов: {args.output}/lemmas_vectors.json")


if __name__ == "__main__":
    main()
```

### src/script3_ngrams.py

Использует `save_json`.

```python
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
```

### src/script4_syntax.py

Полностью переписан: в spaCy передаётся исходный текст; леммы берутся через pymorphy3 из `token.text`; связь ROOT с самим собой исключена; пары упорядочены (голова → зависимое) с типом связи; контекст пары собирается по внешним связям в каждом вхождении.

```python
"""
Скрипт 4: Векторы слов по синтаксическим зависимостям.
Контекст строится по связям в синтаксическом дереве с учётом
направления и типа зависимости. Из пар «голова — зависимое»
выделяются неслучайные словосочетания по PMI; для каждой пары
сохраняется вектор контекста, собранный по внешним связям
в конкретных вхождениях.
"""
import argparse
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import spacy

from common import get_morph, process_documents, save_json


def load_nlp() -> spacy.language.Language:
    try:
        return spacy.load("ru_core_news_sm")
    except OSError:
        raise RuntimeError(
            "Модель spaCy 'ru_core_news_sm' не найдена. "
            "Установите: python -m spacy download ru_core_news_sm"
        )


def lemma_of(token) -> str:
    """Лемма токена через pymorphy3 (по token.text)."""
    if not token.is_alpha:
        return ""
    morph = get_morph()
    parsed = morph.parse(token.text.lower())
    return parsed[0].normal_form if parsed else token.text.lower()


def collect_pair_occurrences(
    documents: Dict[str, Dict], nlp
) -> Tuple[Counter, Counter, Counter, Dict[str, Counter]]:
    """
    Собирает:
      - pair_freq[(head, dep, dep_type)] — частота упорядоченной пары
      - word_freq[w] — сколько раз слово w встречается в парах
      - total_pairs — общее число пар
      - pair_contexts[key] — агрегированный контекст пары
    """
    nlp.max_length = 1_500_000

    pair_freq: Counter = Counter()
    word_freq: Counter = Counter()
    total_pairs = 0
    pair_contexts: Dict[str, Counter] = defaultdict(Counter)

    for doc_data in documents.values():
        raw = doc_data["raw"]
        if not raw.strip():
            continue
        doc = nlp(raw)

        for token in doc:
            # Исключаем корень, связанный сам с собой
            if token.head is token:
                continue
            if not token.is_alpha or not token.head.is_alpha:
                continue

            head_lemma = lemma_of(token.head)
            dep_lemma = lemma_of(token)
            dep_type = token.dep_
            if not head_lemma or not dep_lemma:
                continue

            pair_key = f"{head_lemma}->{dep_lemma}|{dep_type}"
            pair_freq[(head_lemma, dep_lemma, dep_type)] += 1
            word_freq[head_lemma] += 1
            word_freq[dep_lemma] += 1
            total_pairs += 1

            # Внешние связи — контекст пары в этом вхождении
            ctx: List[str] = []

            # Связи головы (дети, кроме текущего зависимого; её родитель)
            for child in token.head.children:
                if child.i == token.i:
                    continue
                if not child.is_alpha:
                    continue
                ctx.append(f"{child.dep_}:{lemma_of(child)}")
            if token.head.head is not token.head and token.head.head.is_alpha:
                ctx.append(f"{token.head.head.dep_}:{lemma_of(token.head.head)}")

            # Связи зависимого (его дети; его родитель — это голова, пропускаем)
            for child in token.children:
                if not child.is_alpha:
                    continue
                ctx.append(f"{child.dep_}:{lemma_of(child)}")

            for c in ctx:
                pair_contexts[pair_key][c] += 1

    return pair_freq, word_freq, total_pairs, pair_contexts


def compute_pmi(count_xy: int, count_x: int, count_y: int, total: int) -> float:
    if count_xy == 0 or count_x == 0 or count_y == 0 or total == 0:
        return 0.0
    p_xy = count_xy / total
    p_x = count_x / total
    p_y = count_y / total
    return math.log2(p_xy / (p_x * p_y))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Векторы слов по синтаксическим зависимостям"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--min-pmi", type=float, default=1.0)
    args = parser.parse_args()

    nlp = load_nlp()
    documents = process_documents(args.input)

    pair_freq, word_freq, total_pairs, pair_contexts = collect_pair_occurrences(
        documents, nlp
    )

    # Отбор неслучайных пар по PMI
    selected_pairs: List[Tuple[str, str, str]] = []
    for (h, d, t), cnt in pair_freq.items():
        if cnt < args.min_freq:
            continue
        pmi = compute_pmi(cnt, word_freq[h], word_freq[d], total_pairs)
        if pmi >= args.min_pmi:
            selected_pairs.append((h, d, t))

    # Итоговые векторы: слова + словосочетания
    result: Dict[str, Dict[str, int]] = {}

    # Векторы отдельных слов — их синтаксические связи (направленные)
    word_vectors: Dict[str, Counter] = defaultdict(Counter)
    for (h, d, t), cnt in pair_freq.items():
        word_vectors[h][f"{t}->{d}"] += cnt
        word_vectors[d][f"{t}<-{h}"] += cnt
    for w, ctx in word_vectors.items():
        result[w] = dict(ctx)

    # Векторы словосочетаний — по внешним связям
    for h, d, t in selected_pairs:
        key = f"{h}->{d}|{t}"
        if key in pair_contexts:
            result[key] = dict(pair_contexts[key])

    save_json(result, f"{args.output}/syntax_vectors.json")
    print(f"Скрипт 4 готов: пар отобрано {len(selected_pairs)}")


if __name__ == "__main__":
    main()
```

## Актуальные схемы выходных JSON

### `wordforms_vectors.json` и `lemmas_vectors.json`

```json
{
  "subdir/doc1.txt": {
    "freq":  { "красивый": 1, "дом": 2, "дома": 1 },
    "tfidf": { "красивый": 0.042, "дома": 0.031 }
  }
}
```

- Ключ верхнего уровня — относительный путь файла с расширением.
- `freq[term]` — число вхождений словоформы/леммы в документе.
- `tfidf[term]` — `(freq/|doc|) * log(N / df)`. **Координаты с нулевым весом отсутствуют** (например, когда слово встречается во всех документах, `IDF = log(1) = 0`).

### `ngrams_vectors.json`

```json
{
  "идти":        { "дом": 3, "работа": 1 },
  "красивый_дом":{ "большой": 2, "старый": 1 }
}
```

- Ключ — либо лемма, либо словосочетание `w1_w2` (порядок как в тексте).
- Значение — частота появления контекстной леммы в окне ±`window` вокруг целевой единицы.

### `syntax_vectors.json`

```json
{
  "идти": { "nsubj->дом": 3, "advmod<-быстро": 1 },
  "дом->красивый|amod": { "nsubj->стоять": 2, "obl<-на": 1 }
}
```

- Для отдельной леммы: ключи контекста имеют вид `тип->сосед` (сосед — зависимое от слова) или `тип<-сосед` (сосед — голова слова). Значение — число таких связей в корпусе.
- Для словосочетания ключ имеет вид `голова->зависимое|тип_связи`. Значение — частота конкретной внешней связи во всех вхождениях этой пары (с учётом направления и типа).

## Команды запуска

```bash
python src/script1_wordforms.py --input input --output output
python src/script2_lemmas.py   --input input --output output
python src/script3_ngrams.py   --input input --output output
python src/script4_syntax.py   --input input --output output
```

## Проверка с отсутствующей папкой `output`

```bash
# 1. Убедимся, что выходной папки нет
rm -rf output

# 2. Создадим мини-корпус
mkdir -p input
cat > input/doc1.txt <<'EOF'
Красивый дом стоит на горе. Дом очень большой.
EOF
cat > input/doc2.txt <<'EOF'
Я иду домой. Домой идти далеко.
EOF

# 3. Запускаем в несуществующую вложенную папку — она должна создаться сама
python src/script1_wordforms.py --input input --output output/run1
python src/script2_lemmas.py   --input input --output output/run1
python src/script3_ngrams.py   --input input --output output/run1
python src/script4_syntax.py   --input input --output output/run1

# 4. Проверка
ls output/run1
# Ожидается:
# lemmas_vectors.json  ngrams_vectors.json  syntax_vectors.json  wordforms_vectors.json

# 5. Быстрая содержательная проверка
python - <<'PY'
import json
for f in ["wordforms_vectors","lemmas_vectors","ngrams_vectors","syntax_vectors"]:
    d = json.load(open(f"output/run1/{f}.json", encoding="utf-8"))
    print(f, "->", list(d.keys())[:3], "sample:", next(iter(d.values())) if d else None)
PY
```

Ожидаемое поведение:
- Папка `output/run1/` создаётся автоматически, включая родителя `output/`.
- В `wordforms_vectors.json` и `lemmas_vectors.json` в `tfidf` нет координат со значением `0`.
- В `syntax_vectors.json` нет пар вида `X->X|ROOT` (корень с самим собой исключён), а ключи пар сохраняют порядок `голова->зависимое|тип`.
- Все четыре JSON-файла имеют разные имена и лежат в одной выходной папке при последовательном запуске.