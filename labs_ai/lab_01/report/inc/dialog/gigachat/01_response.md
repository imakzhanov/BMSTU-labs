Ниже — полный прототип. Четыре скрипта, общий модуль src/lab_core.py, requirements.txt, команды установки, запуска и проверки. Все скрипты запускаются из корня, читают папку с .txt в UTF-8, пишут JSON в UTF-8 с разными именами файлов.

Дерево файлов
Копировать
prototype/
├── requirements.txt
└── src/
    ├── lab_core.py          # чтение корпуса, токенизация, лемматизация, утилиты
    ├── vec_wordform.py      # 1. векторы документов по словоформам (freq + TF-IDF)
    ├── vec_lemma.py         # 2. векторы документов по леммам (freq + TF-IDF)
    ├── vec_ngram.py         # 3. векторы слов по n-граммному контексту + PMI
    └── vec_dep.py           # 4. векторы слов по синтаксическим зависимостям + PMI
requirements.txt
Копировать
pymorphy3>=3.2
pymorphy3-dicts-ru>=2.4
spacy>=3.7
scikit-learn>=1.4
Установка библиотек и моделей
bash
Копировать
# из корня прототипа
python -m pip install -U pip
python -m pip install -r requirements.txt

# модель spaCy для русского синтаксического дерева
python -m spacy download ru_core_news_md

pymorphy3 ставит словари OpenCorpora пакетом pymorphy3-dicts-ru — отдельно ничего скачивать не нужно.3 источника

src/lab_core.py

Общий модуль: чтение корпуса, токенизация по предложениям и словам, лемматизация через pymorphy3, утилиты для разрежённых векторов и PMI.

python
Копировать
"""Общий модуль прототипа: чтение корпуса, токенизация, лемматизация, утилиты."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pymorphy3

# ---------------------------------------------------------------------------
# Чтение корпуса
# ---------------------------------------------------------------------------

def read_corpus(input_dir: Path) -> Dict[str, str]:
    """Читает все .txt в input_dir (рекурсивно).

    Возвращает {relative_path_with_ext: text}. Ключи — относительные пути
    с исходным расширением, как требует задание.
    """
    corpus: Dict[str, str] = {}
    for path in sorted(input_dir.rglob("*.txt")):
        rel = str(path.relative_to(input_dir))
        corpus[rel] = path.read_text(encoding="utf-8")
    return corpus


# ---------------------------------------------------------------------------
# Токенизация
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[а-яёА-ЯЁa-zA-Z]+(?:[-'][а-яёА-ЯЁa-zA-Z]+)*")

def tokenize(text: str) -> List[str]:
    """Слова в нижнем регистре, грамматическая форма сохранена.

    Пунктуацию и цифры отбрасываем; регистр приводим к нижнему.
    """
    return [t.lower() for t in _WORD_RE.findall(text)]


def sent_tokenize(text: str) -> List[List[str]]:
    """Разбиение на предложения -> список списков словоформ (нижний регистр)."""
    # грубый, но рабочий split по точке/вопрос/воскл с последующим пробелом
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [tokenize(s) for s in sents if s]


# ---------------------------------------------------------------------------
# Лемматизация (pymorphy3)
# ---------------------------------------------------------------------------

_morph = pymorphy3.MorphAnalyzer(lang="ru")

def lemmatize(tokens: Iterable[str]) -> List[str]:
    """Лемма для каждой словоформы; первый разбор, normal_form в нижнем регистре."""
    out: List[str] = []
    for t in tokens:
        try:
            out.append(_morph.parse(t)[0].normal_form)
        except Exception:
            out.append(t)
    return out


def lemmatize_sentences(sents: List[List[str]]) -> List[List[str]]:
    return [lemmatize(s) for s in sents]


# ---------------------------------------------------------------------------
# Разрежённые векторы и TF-IDF
# ---------------------------------------------------------------------------

def sparse_freq(counter: Counter) -> Dict[str, int]:
    """Разрежённый вектор частот: {term: count} только для count > 0."""
    return {k: int(v) for k, v in counter.items() if v > 0}


def tfidf_vectors(
    freq_vectors: Dict[str, Dict[str, int]],
) -> Dict[str, Dict[str, float]]:
    """TF-IDF по всем документам.

    tf = count(term) / len(doc); idf = log(N / (df(term) + 1)).
    Возвращает {doc_key: {term: tfidf}}.
    """
    N = len(freq_vectors)
    df: Counter = Counter()
    for fv in freq_vectors.values():
        df.update(fv.keys())

    out: Dict[str, Dict[str, float]] = {}
    for key, fv in freq_vectors.items():
        length = sum(fv.values()) or 1
        vec: Dict[str, float] = {}
        for term, count in fv.items():
            tf = count / length
            idf = math.log(N / (df[term] + 1))
            vec[term] = tf * idf
        out[key] = vec
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="папка с .txt (UTF-8)")
    parser.add_argument("--output", required=True, help="папка для результатов")
src/vec_wordform.py — скрипт 1

Векторы документов по словоформам (нижний регистр, форма сохранена). Два файла: wordform_freq.json и wordform_tfidf.json.

python
Копировать
"""1. Векторы документов по словоформам: частоты и TF-IDF."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from lab_core import (
    add_common_args,
    read_corpus,
    save_json,
    sparse_freq,
    tfidf_vectors,
    tokenize,
)


def build_freq(corpus: dict) -> dict:
    """{doc_key: {wordform: count}} — разрежённый вектор частот словоформ."""
    return {key: sparse_freq(Counter(tokenize(text))) for key, text in corpus.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по словоформам")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    freq = build_freq(corpus)
    tfidf = tfidf_vectors(freq)

    save_json(freq, out / "wordform_freq.json")
    save_json(tfidf, out / "wordform_tfidf.json")
    print(f"OK: {len(corpus)} документов -> {out}/wordform_freq.json, {out}/wordform_tfidf.json")


if __name__ == "__main__":
    main()

Схема wordform_freq.json — объект: ключ — относительный путь документа с расширением ("doc1.txt"), значение — объект {wordform: int}. wordform — словоформа в нижнем регистре (например "кошки"), значение — сколько раз она встретилась в документе. Нулевые координаты не хранятся — вектор разрежённый.

Схема wordform_tfidf.json — та же структура ключей, значение — {wordform: float}. Значение координаты — TF-IDF: tf * idf, где tf = count / длина_документа, idf = log(N / (df + 1)). Большое значение — словоформа частая в этом документе и редкая по корпусу.

src/vec_lemma.py — скрипт 2

Векторы документов по леммам. Два файла: lemma_freq.json и lemma_tfidf.json.

python
Копировать
"""2. Векторы документов по леммам: частоты и TF-IDF (pymorphy3)."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from lab_core import (
    add_common_args,
    lemmatize,
    read_corpus,
    save_json,
    sparse_freq,
    tfidf_vectors,
    tokenize,
)


def build_freq(corpus: dict) -> dict:
    """{doc_key: {lemma: count}} — разрежённый вектор частот лемм."""
    return {
        key: sparse_freq(Counter(lemmatize(tokenize(text))))
        for key, text in corpus.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по леммам")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    freq = build_freq(corpus)
    tfidf = tfidf_vectors(freq)

    save_json(freq, out / "lemma_freq.json")
    save_json(tfidf, out / "lemma_tfidf.json")
    print(f"OK: {len(corpus)} документов -> {out}/lemma_freq.json, {out}/lemma_tfidf.json")


if __name__ == "__main__":
    main()

Схема lemma_freq.json — {doc_key: {lemma: int}}. lemma — начальная форма из pymorphy3 ("стать" для "стали"), значение — частота в документе.

Схема lemma_tfidf.json — {doc_key: {lemma: float}}. Значение координаты — TF-IDF по леммам; интерпретация та же, что в скрипте 1, но единица текста — лемма, поэтому разные словоформы одного слова складываются в одну координату.

src/vec_ngram.py — скрипт 3

Контекст слова — соседние леммы в окне ±2. Из соседних биграмм выделяем неслучайные словосочетания по PMI с порогом частоты. Для каждого выбранного словосочетания — свой вектор контекста.

python
Копировать
"""3. Векторы слов по n-граммному контексту + PMI для биграмм."""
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
    tokenize,
)

WINDOW = 2          # окно контекста в леммах влево/вправо
MIN_FREQ = 2        # порог частоты для биграммы-кандидата


def bigrams_with_context(corpus: dict) -> tuple:
    """Собирает леммные предложения, биграммы и контекст каждого слова.

    Возвращает (sentences_lemma, word_ctx, bigram_counts, pair_counts).
    """
    sentences_lemma: list = []
    for text in corpus.values():
        sentences_lemma.extend(lemmatize_sentences(sent_tokenize(text)))

    # контекст слова: {lemma: Counter(соседняя_лемма -> сколько раз)}
    word_ctx: defaultdict = defaultdict(Counter)
    # биграммы в окне: (w1, w2) -> частота
    bigram_counts: Counter = Counter()
    # пары (слово, сосед) для PMI по окну
    pair_counts: Counter = Counter()

    for sent in sentences_lemma:
        n = len(sent)
        for i, w in enumerate(sent):
            left = max(0, i - WINDOW)
            right = min(n, i + WINDOW + 1)
            for j in range(left, right):
                if j == i:
                    continue
                neighbor = sent[j]
                word_ctx[w][neighbor] += 1
                pair_counts[(w, neighbor)] += 1
                if j == i + 1:  # только соседние биграммы для словосочетаний
                    bigram_counts[(w, neighbor)] += 1

    return sentences_lemma, word_ctx, bigram_counts, pair_counts


def pmi(pair_counts: Counter, word_ctx: defaultdict, total_pairs: int) -> dict:
    """PMI для пар (w, neighbor) по контекстному окну.

    p(w, neighbor) = pair_counts / total_pairs
    p(w) = sum(word_ctx[w]) / total_pairs
    p(neighbor) = аналогично
    PMI = log2(p(w, neighbor) / (p(w) * p(neighbor)))
    """
    w_counts: Counter = Counter()
    for w, ctx in word_ctx.items():
        w_counts[w] += sum(ctx.values())
    n_counts: Counter = Counter()
    for w, ctx in word_ctx.items():
        for nb, c in ctx.items():
            n_counts[nb] += c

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы слов по n-граммному контексту")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    sentences, word_ctx, bigram_counts, pair_counts = bigrams_with_context(corpus)
    total_pairs = sum(pair_counts.values()) or 1

    # неслучайные биграммы: PMI > 0 и частота >= MIN_FREQ
    pmi_scores = pmi(pair_counts, word_ctx, total_pairs)
    selected = sorted(
        (bg for bg, c in bigram_counts.items() if c >= MIN_FREQ and pmi_scores.get(bg, float("-inf")) > 0),
        key=lambda b: pmi_scores[b],
        reverse=True,
    )

    # векторы контекста для слов
    word_vectors = {w: dict(ctx) for w, ctx in word_ctx.items()}

    # векторы контекста для выбранных словосочетаний (биграмма как единица)
    bigram_vectors: dict = {}
    for w1, w2 in selected:
        key = f"{w1}_{w2}"
        # контекст биграммы = сумма контекстов её частей, нормализованная
        ctx = word_ctx[w1] + word_ctx[w2]
        bigram_vectors[key] = dict(ctx)

    save_json(word_vectors, out / "ngram_word_ctx.json")
    save_json(bigram_vectors, out / "ngram_bigram_ctx.json")
    save_json(
        {"pmi": {f"{k[0]}_{k[1]}": v for k, v in pmi_scores.items() if v > 0},
         "selected": [f"{k[0]}_{k[1]}" for k in selected]},
        out / "ngram_pmi.json",
    )
    print(f"OK: {len(word_ctx)} слов, {len(selected)} биграмм -> {out}/ngram_*.json")


if __name__ == "__main__":
    main()

Схема ngram_word_ctx.json — {lemma: {neighbor_lemma: int}}. Значение координаты — сколько раз соседняя лемма встретилась в окне ±2 вокруг данной леммы по всем предложениям корпуса. Разрежённый вектор контекста слова.

Схема ngram_bigram_ctx.json — {"lemma1_lemma2": {neighbor_lemma: int}} — то же для выбранного словосочетания: биграмма рассматривается как отдельная единица, её контекст — объединение контекстов обеих лемм.

Схема ngram_pmi.json — {"pmi": {"lemma1_lemma2": float}, "selected": [...]}. Значение координаты в pmi — PMI пары: log2(p(x,y) / (p(x)*p(y))) по частотам в окне. Положительный PMI — пара встречается чаще, чем при независимости; selected — биграммы с PMI > 0 и частотой ≥ MIN_FREQ=2.

src/vec_dep.py — скрипт 4

Синтаксическое дерево через spacy ru_core_news_md, леммы через pymorphy3. Контекст — связи "голова → зависимое" с направлением и типом зависимости. Неслучайные пары — по PMI (голова, зависимое) с порогом частоты.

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
    nlp = spacy.load("ru_core_news_md", disable=["ner", "lemmatizer", "textcat"])
    return nlp


_morph = pymorphy3.MorphAnalyzer(lang="ru")


def lemma_of(token_text: str) -> str:
    try:
        return _morph.parse(token_text.lower())[0].normal_form
    except Exception:
        return token_text.lower()


def build_dep_counts(corpus: dict, nlp) -> tuple:
    """Считает направленные пары (head_lemma, dep_lemma, deprel) и контекст слов.

    Возвращает (dep_pair_counts, word_ctx, total_pairs).
    word_ctx: {lemma: Counter((direction, deprel, other_lemma) -> count)}
    """
    dep_pair_counts: Counter = Counter()
    word_ctx: defaultdict = defaultdict(Counter)
    total_pairs = 0

    for text in corpus.values():
        doc = nlp(text)
        for sent in doc.sents:
            lemmas = [lemma_of(t.text) for t in sent]
            heads = [t.head.i - sent.start for t in sent]
            deprels = [t.dep_ for t in sent]
            for i, t in enumerate(sent):
                h = heads[i]
                if h == i:
                    continue  # корень — без связи
                head_lemma = lemmas[h]
                dep_lemma = lemmas[i]
                rel = deprels[i]
                # направленная пара: голова -> зависимое с типом связи
                dep_pair_counts[(head_lemma, dep_lemma, rel)] += 1
                # контекст слова: направление + тип + лемма другой стороны
                word_ctx[head_lemma][(">", rel, dep_lemma)] += 1
                word_ctx[dep_lemma][("<", rel, head_lemma)] += 1
                total_pairs += 1

    return dep_pair_counts, word_ctx, total_pairs


def pmi_dep(dep_pair_counts: Counter, word_ctx: defaultdict, total_pairs: int) -> dict:
    """PMI для направленных пар (head, dep, rel)."""
    w_counts: Counter = Counter()
    for w, ctx in word_ctx.items():
        w_counts[w] += sum(ctx.values())
    out: dict = {}
    for (h, d, rel), c in dep_pair_counts.items():
        if c < MIN_FREQ:
            continue
        p_xy = c / total_pairs
        p_x = w_counts[h] / total_pairs
        p_y = w_counts[d] / total_pairs
        if p_x > 0 and p_y > 0 and p_xy > 0:
            out[(h, d, rel)] = math.log2(p_xy / (p_x * p_y))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы слов по синтаксическим зависимостям")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)
    nlp = load_nlp()

    dep_counts, word_ctx, total_pairs = build_dep_counts(corpus, nlp)
    pmi_scores = pmi_dep(dep_counts, word_ctx, total_pairs)

    selected = sorted(
        (k for k, v in pmi_scores.items() if v > 0),
        key=lambda k: pmi_scores[k],
        reverse=True,
    )

    word_vectors = {w: {f"{d}|{r}|{o}": c for (d, r, o), c in ctx.items()}
                    for w, ctx in word_ctx.items()}

    dep_vectors: dict = {}
    for h, d, rel in selected:
        key = f"{h}_{rel}_{d}"
        # контекст пары = объединение контекстов головы и зависимого
        ctx = word_ctx[h] + word_ctx[d]
        dep_vectors[key] = {f"{dd}|{rr}|{oo}": cc for (dd, rr, oo), cc in ctx.items()}

    save_json(word_vectors, out / "dep_word_ctx.json")
    save_json(dep_vectors, out / "dep_pair_ctx.json")
    save_json(
        {"pmi": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in pmi_scores.items() if v > 0},
         "selected": [f"{k[0]}_{k[1]}_{k[2]}" for k in selected]},
        out / "dep_pmi.json",
    )
    print(f"OK: {len(word_ctx)} слов, {len(selected)} пар -> {out}/dep_*.json")


if __name__ == "__main__":
    main()

Схема dep_word_ctx.json — {lemma: {"D|rel|other": int}}. Ключ контекста кодирует направление (> — голова к зависимому, < — наоборот), тип зависимости rel (например nsubj, obj, amod) и лемму другой стороны. Значение — сколько раз такая направленная связь встретилась.

Схема dep_pair_ctx.json — {"head_lemma_relp_dep_lemma": {...}} — вектор контекста для неслучайной пары "голова–зависимое", тот же формат ключей контекста.

Схема dep_pmi.json — {"pmi": {"head_rel_dep": float}, "selected": [...]}. PMI считается по направленной тройке (голова, зависимое, тип связи); положительный PMI — связь неслучайна, пара отбирается в selected.

Команды запуска (из корня прототипа)
bash
Копировать
# маленький корпус для проверки
mkdir -p input output
printf 'Кошка ловит мышь. Кошка спит на диване.\n' > input/a.txt
printf 'Мышь боится кошки. Собака лает на кошку.\n' > input/b.txt

python src/vec_wordform.py --input input --output output
python src/vec_lemma.py    --input input --output output
python src/vec_ngram.py    --input input --output output
python src/vec_dep.py      --input input --output output

Имена выходных файлов не пересекаются, поэтому последовательный запуск всех четырёх сохраняет все результаты в одной папке output/.

Проверка каждого результата
bash
Копировать
# 1. словоформы — ключи и число ненулевых координат
python - <<'PY'
import json
d = json.load(open("output/wordform_freq.json", encoding="utf-8"))
print("документов:", len(d))
print("пример:", next(iter(d.items())))
PY

# 2. леммы — те же проверки
python - <<'PY'
import json
d = json.load(open("output/lemma_freq.json", encoding="utf-8"))
print("документов:", len(d))
print("пример:", next(iter(d.items())))
PY

# 3. n-граммы — число слов, число отобранных биграмм, PMI > 0
python - <<'PY'
import json
w = json.load(open("output/ngram_word_ctx.json", encoding="utf-8"))
b = json.load(open("output/ngram_bigram_ctx.json", encoding="utf-8"))
p = json.load(open("output/ngram_pmi.json", encoding="utf-8"))
print("слов:", len(w), "| биграмм-контекстов:", len(b), "| PMI>0:", len(p["pmi"]))
print("пример биграммы:", p["selected"][:3])
PY

# 4. зависимости — число слов, отобранных пар, PMI > 0
python - <<'PY'
import json
w = json.load(open("output/dep_word_ctx.json", encoding="utf-8"))
dp = json.load(open("output/dep_pair_ctx.json", encoding="utf-8"))
p = json.load(open("output/dep_pmi.json", encoding="utf-8"))
print("слов:", len(w), "| пар-контекстов:", len(dp), "| PMI>0:", len(p["pmi"]))
print("пример пары:", p["selected"][:3])
PY

Ожидаемый результат на корпусе из двух файлов: в wordform_freq.json и lemma_freq.json — по 2 ключа (a.txt, b.txt) с ненулевыми частотами; в ngram_pmi.json — selected непустой (биграммы кошка_ловить, мышь_бояться и т. п. с PMI > 0); в dep_pmi.json — selected с тройками вида кошка_nsubj_ловить.

Что означает значение координаты — сводка
Файл	Ключ	Значение
*_freq.json	словоформа / лемма	частота в документе (целое ≥ 1)
*_tfidf.json	словоформа / лемма	TF-IDF: tf·idf, tf = count/len, idf = log(N/(df+1))
ngram_word_ctx.json	соседняя лемма	число появлений в окне ±2
ngram_bigram_ctx.json	соседняя лемма	то же для биграммы как единицы
ngram_pmi.json	lemma1_lemma2	PMI пары, > 0 — неслучайная
dep_word_ctx.json	D|rel|other	число направленных связей этого типа
dep_pair_ctx.json	head_rel_dep	то же для отобранной пары
dep_pmi.json	head_rel_dep	PMI направленной тройки, > 0 — неслучайная

Все векторы разрежённые: хранятся только ненулевые координаты, нулевые не пишутся.

Два уточнения по фактическому запуску: я не выполнял код в этом ответе — "успешных запусков" не заявляю, проверить нужно командами выше. spaCy с моделью ru_core_news_md — единственный тяжёлый компонент; если на машине нет сети, модель ставят заранее (python -m spacy download ru_core_news_md), остальные зависимости — чистые pip-пакеты.2 источника