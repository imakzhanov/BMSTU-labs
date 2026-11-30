## Исправленный `src/script4_syntax.py`

Ключевые правки:
- Корневое ребро определяется через `token.head.i == token.i` (надёжнее, чем `is`).
- Та же проверка используется при сборе внешнего входящего контекста головы пары.
- Внешняя входящая связь головы пары подписывается типом `token.head.dep_` (тип самого ребра головы к её родителю).
- Стрелки `->` / `<-` показывают направление ребра в дереве: `->` — от слова/пары к внешнему, `<-` — от внешнего к слову/паре.
- Отобранные пары записываются даже с пустым контекстом.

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


def is_root_link(token) -> bool:
    """Токен связан сам с собой (корень дерева предложений)."""
    return token.head.i == token.i


def collect_pair_occurrences(
    documents: Dict[str, Dict], nlp
) -> Tuple[Counter, Counter, int, Dict[str, Counter]]:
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
            # Пропускаем корневое ребро (голова == сам токен)
            if is_root_link(token):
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

            # --- Внешние связи — контекст пары в этом вхождении ---
            ctx: List[str] = []

            # 1) Дети головы (кроме текущего зависимого) — исходящие рёбра
            for child in token.head.children:
                if child.i == token.i:
                    continue
                if not child.is_alpha:
                    continue
                ctx.append(f"{child.dep_}->{lemma_of(child)}")

            # 2) Родитель головы — входящее ребро к голове пары.
            #    Подписываем типом самого ребра головы (token.head.dep_).
            #    Пропускаем, если голова сама является корнем предложения.
            if (
                not is_root_link(token.head)
                and token.head.head.is_alpha
            ):
                ctx.append(
                    f"{token.head.dep_}<-{lemma_of(token.head.head)}"
                )

            # 3) Дети зависимого — исходящие рёбра от зависимого.
            #    (Входящее ребро зависимого — это сама голова пары, пропускаем.)
            for child in token.children:
                if not child.is_alpha:
                    continue
                ctx.append(f"{child.dep_}->{lemma_of(child)}")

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

    # Векторы словосочетаний — по внешним связям.
    # Записываем все отобранные пары, даже с пустым контекстом.
    for h, d, t in selected_pairs:
        key = f"{h}->{d}|{t}"
        result[key] = dict(pair_contexts.get(key, Counter()))

    save_json(result, f"{args.output}/syntax_vectors.json")
    print(f"Скрипт 4 готов: пар отобрано {len(selected_pairs)}")


if __name__ == "__main__":
    main()
```

## Мини-проверка

Проверяет:
1. Отсутствие корневых петель (`ROOT` в типах связей, самосвязей `X->X|...`).
2. Наличие направлений `->` и `<-` в контекстах пар.
3. Наличие пар даже с пустым контекстом.

```bash
rm -rf output
mkdir -p input
cat > input/doc1.txt <<'EOF'
Красивый дом стоит на горе. Дом очень большой.
EOF
cat > input/doc2.txt <<'EOF'
Я иду домой. Домой идти далеко.
EOF
cat > input/doc3.txt <<'EOF'
Красивый дом стоит рядом. Большой дом виден издалека.
EOF

python src/script4_syntax.py --input input --output output --min-freq 2 --min-pmi 0.0

python - <<'PY'
import json, re

d = json.load(open("output/syntax_vectors.json", encoding="utf-8"))

# 1) Нет корневых петель
bad_root = [k for k in d if re.search(r"\|ROOT\b", k)]
bad_self = [k for k in d if re.match(r"^([^|]+)->\1\|", k)]
bad_root_ctx = [
    (k, c) for k, v in d.items() if "|" in k
    for c in v if re.search(r"\bROOT\b", c)
]
print("ROOT в ключах пар:", bad_root)
print("Самосвязи X->X:", bad_self)
print("ROOT в контекстах:", bad_root_ctx)

# 2) Направления в контекстах пар
pair_keys = [k for k in d if "|" in k]
has_out = any(any("->" in c for c in v) for k, v in d.items() if "|" in k)
has_in  = any(any("<-" in c for c in v) for k, v in d.items() if "|" in k)
print("Пар всего:", len(pair_keys))
print("Есть исходящие (->) в контексте пары:", has_out)
print("Есть входящие  (<-) в контексте пары:", has_in)

# 3) Пары с пустым контекстом тоже записаны
empty = [k for k in pair_keys if not d[k]]
print("Пар с пустым контекстом:", len(empty), "примеры:", empty[:3])

# Пример
if pair_keys:
    k = pair_keys[0]
    print("Пример пары:", k, "->", d[k])
PY
```

Ожидаемый вывод проверки:
- `ROOT в ключах пар: []`
- `Самосвязи X->X: []`
- `ROOT в контекстах: []`
- `Есть исходящие (->) в контексте пары: True`
- `Есть входящие  (<-) в контексте пары: True` (если в корпусе есть пары с родителем у головы)
- Пары с пустым контекстом присутствуют (если для какой-то отобранной пары не нашлось внешних связей).
- Пример пары имеет ключ вида `голова->зависимое|тип`, а значения контекста — строки со стрелками `->` и/или `<-`.

Имя выходного файла (`syntax_vectors.json`) и CLI (`--input`, `--output`, `--min-freq`, `--min-pmi`) сохранены.