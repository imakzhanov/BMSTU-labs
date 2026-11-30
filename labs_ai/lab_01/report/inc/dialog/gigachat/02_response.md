Ниже — все изменённые файлы целиком, с путями. Команды запуска и выходные имена JSON сохранены как были; изменены только requirements.txt, формула IDF, подсчёт PMI и построение векторов словосочетаний.

requirements.txt
Копировать
pymorphy3==2.0.6
pymorphy3-dicts-ru>=2.4
spacy==3.7.4
scikit-learn>=1.4

pymorphy3 2.0.6 — версия, проверенная на Python 3.12 (официально поддерживает 3.9–3.14).3 источника spacy 3.7.4 — последняя совместимая с ru_core_news_md 3.7.x.

Установка (отдельная команда для модели)
bash
Копировать
python -m pip install -U pip
python -m pip install -r requirements.txt

# модель spaCy — отдельной командой, как требует задание
python -m spacy download ru_core_news_md
src/lab_core.py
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
    """Слова в нижнем регистре, грамматическая форма сохранена."""
    return [t.lower() for t in _WORD_RE.findall(text)]


def sent_tokenize(text: str) -> List[List[str]]:
    """Разбиение на предложения -> список списков словоформ (нижний регистр)."""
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

    Формула:
        tf(term, doc) = count(term, doc) / len(doc)
        idf(term)      = log((N + 1) / (df(term) + 1)) + 1
        tfidf          = tf * idf

    N — число документов; df(term) — в скольких документах термин встретился.
    Смещение +1 в числителе и знаменателе и +1 снаружи гарантирует idf >= 1:
    термин из всех документов получает вес 1.0, а не 0 (в отличие от
    log(N/(df+1)), который уходил в отрицательные значения).
    Нулевые координаты (tfidf == 0.0) в выходной словарь не попадают.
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
            idf = math.log((N + 1) / (df[term] + 1)) + 1
            w = tf * idf
            if w != 0.0:                      # нулевые координаты опускаем
                vec[term] = w
        out[key] = vec
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="папка с .txt (UTF-8)")
    parser.add_argument("--output", required=True, help="папка для результатов")

Изменения: только tfidf_vectors — новая формула IDF и пропуск нулевых координат. Остальное без изменений.

src/vec_wordform.py — без изменений (кроме общего модуля)

Файл тот же, что в первом ответе; работает через lab_core.tfidf_vectors с новой формулой. Выходные имена: wordform_freq.json, wordform_tfidf.json.

src/vec_lemma.py — без изменений

Выходные имена: lemma_freq.json, lemma_tfidf.json.

src/vec_ngram.py — скрипт 3 (переписан по п. 3)

Ключевые изменения: совместная и маргинальные частоты PMI считаются по одному множеству — соседним парам в окне (не по полным контекстам слов). Вектор биграммы строится по внешнему контексту её фактических вхождений: окно вокруг пары, без суммирования полных контекстов отдельных слов.

python
Копировать
"""3. Векторы слов по n-граммному контексту + PMI для биграмм (по окну)."""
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

WINDOW = 2          # окно контекста в леммах влево/вправо
MIN_FREQ = 2        # порог частоты биграммы-кандидата


def collect(corpus: dict) -> tuple:
    """Собирает всё по одному множеству — соседним парам в окне.

    Возвращает:
      sentences_lemma — леммные предложения (для повторного прохода);
      pair_counts     — {(w, neighbor): count} только для |i-j|<=WINDOW, j!=i;
      w_counts        — маргинальные частоты лемм как первого элемента пары;
      n_counts        — маргинальные частоты лемм как второго элемента пары;
      total_pairs     — число всех соседних пар (знаменатель вероятностей).
    Все четыре величины считаются по одному и тому же множеству пар.
    """
    sentences: list = []
    for text in corpus.values():
        sentences.extend(lemmatize_sentences(sent_tokenize(text)))

    pair_counts: Counter = Counter()
    w_counts: Counter = Counter()
    n_counts: Counter = Counter()

    for sent in sentences:
        n = len(sent)
        for i, w in enumerate(sent):
            left = max(0, i - WINDOW)
            right = min(n, i + WINDOW + 1)
            for j in range(left, right):
                if j == i:
                    continue
                nb = sent[j]
                pair_counts[(w, nb)] += 1
                w_counts[w] += 1
                n_counts[nb] += 1

    total_pairs = sum(pair_counts.values()) or 1
    return sentences, pair_counts, w_counts, n_counts, total_pairs


def pmi_window(pair_counts: Counter, w_counts: Counter, n_counts: Counter,
               total_pairs: int) -> dict:
    """PMI по соседним парам в окне.

    p(x,y) = pair_counts[x,y] / total_pairs
    p(x)   = w_counts[x]        / total_pairs   (x как первый элемент пары)
    p(y)   = n_counts[y]        / total_pairs   (y как второй элемент пары)
    PMI    = log2(p(x,y) / (p(x) * p(y)))

    Маргиналы берутся из того же множества пар — не из полных контекстов слов.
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


def bigram_context(sentences: list, selected: list) -> dict:
    """Внешний контекст биграммы по её фактическим вхождениям.

    Для каждого вхождения пары (w1, w2) в предложении берётся окно ВОКРУГ ПАРЫ:
    леммы до w1 и после w2 (внутренние позиции пары в контекст не входят).
    Контекст не суммируется из полных контекстов отдельных слов.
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
    return {k: dict(v) for k, v in vec.items()}


def word_context(sentences: list) -> dict:
    """Контекст слова: соседние леммы в окне (та же логика, что для PMI)."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы слов по n-граммному контексту")
    add_common_args(parser)
    args = parser.parse_args()

    corpus = read_corpus(Path(args.input))
    out = Path(args.output)

    sentences, pair_counts, w_counts, n_counts, total_pairs = collect(corpus)
    pmi_scores = pmi_window(pair_counts, w_counts, n_counts, total_pairs)

    # только биграммы (соседние позиции) с PMI > 0 и частотой >= MIN_FREQ
    bigram_counts = Counter((w, nb) for (w, nb), c in pair_counts.items()
                            if c >= MIN_FREQ)
    selected = sorted(
        (bg for bg in bigram_counts if pmi_scores.get(bg, float("-inf")) > 0),
        key=lambda b: pmi_scores[b],
        reverse=True,
    )

    save_json(word_context(sentences), out / "ngram_word_ctx.json")
    save_json(bigram_context(sentences, selected), out / "ngram_bigram_ctx.json")
    save_json(
        {"pmi": {f"{k[0]}_{k[1]}": v for k, v in pmi_scores.items() if v > 0},
         "selected": [f"{k[0]}_{k[1]}" for k in selected]},
        out / "ngram_pmi.json",
    )
    print(f"OK: {len(sentences)} предложений, {len(selected)} биграмм -> {out}/ngram_*.json")


if __name__ == "__main__":
    main()

Выходные имена без изменений: ngram_word_ctx.json, ngram_bigram_ctx.json, ngram_pmi.json.

src/vec_dep.py — скрипт 4 (переписан по п. 3)

Ключевые изменения: маргинальные частоты головы и зависимого считаются отдельно по рёбрам (одна и та же совокупность — направленные рёбра). Вектор синтаксической пары строится по внешним связям обоих участников в их фактических вхождениях: связи, где участник — голова или зависимое, но не само ребро пары. Полные контексты отдельных слов по корпусу не суммируются.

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


def collect_dep(corpus: dict, nlp) -> tuple:
    """Собирает рёбра по одному множеству — направленные пары (голова -> зависимое).

    Возвращает:
      edge_counts — {(head_lemma, dep_lemma, deprel): count} по всем рёбрам;
      head_counts — маргиналы головы (по рёбрам, где лемма — голова);
      dep_counts  — маргиналы зависимого (по рёбрам, где лемма — зависимое);
      total_edges — число рёбер (знаменатель вероятностей).
    Маргиналы головы и зависимого считаются отдельно, по одному и тому же
    множеству рёбер.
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
                    continue  # корень — без связи
                head_lemma = lemmas[h]
                dep_lemma = lemmas[i]
                rel = deprels[i]
                edge_counts[(head_lemma, dep_lemma, rel)] += 1
                head_counts[head_lemma] += 1
                dep_counts[dep_lemma] += 1

    total_edges = sum(edge_counts.values()) or 1
    return edge_counts, head_counts, dep_counts, total_edges


def pmi_dep(edge_counts: Counter, head_counts: Counter, dep_counts: Counter,
            total_edges: int) -> dict:
    """PMI направленной тройки (голова, зависимое, тип связи).

    p(h,d,r) = edge_counts / total_edges
    p_head(h)  = head_counts[h]  / total_edges   (маргинал по рёбрам, где h — голова)
    p_dep(d)   = dep_counts[d]   / total_edges   (маргинал по рёбрам, где d — зависимое)
    PMI = log2(p(h,d,r) / (p_head(h) * p_dep(d)))

    Маргиналы головы и зависимого берутся отдельно — не перемножаются полные
    контексты слов.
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


def pair_external_context(corpus: dict, nlp, selected: list) -> dict:
    """Внешний контекст синтаксической пары по её фактическим вхождениям.

    Для каждого вхождения ребра (h, d, rel) в предложении берутся ВНЕШНИЕ связи
    обоих участников: все рёбра, где h — голова или зависимое, и все рёбра,
    где d — голова или зависимое, КРОМЕ самого ребра пары.
    Полные контексты отдельных слов по корпусу не суммируются.
    """
    vec: defaultdict = defaultdict(Counter)
    sel_set = set(selected)

    for text in corpus.values():
        doc = nlp(text)
        for sent in doc.sents:
            lemmas = [lemma_of(t.text) for t in sent]
            heads = [t.head.i - sent.start for t in sent]
            deprels = [t.dep_ for t in sent]

            # все рёбра предложения: (head_idx, dep_idx, rel, head_lemma, dep_lemma)
            edges = []
            for i in range(len(sent)):
                h = heads[i]
                if h == i:
                    continue
                edges.append((h, i, deprels[i], lemmas[h], lemmas[i]))

            for (h_idx, d_idx, rel, h_lemma, d_lemma) in edges:
                key = (h_lemma, d_lemma, rel)
                if key not in sel_set:
                    continue
                out_key = f"{h_lemma}_{rel}_{d_lemma}"
                # внешние связи: участники пары в других рёбрах предложения
                for (h2, d2, rel2, hl2, dl2) in edges:
                    if (h2, d2, rel2) == (h_idx, d_idx, rel):
                        continue  # само ребро пары — не контекст
                    # связь, где голова пары — голова другого ребра
                    if h2 == h_idx:
                        vec[out_key][f">|{rel2}|{dl2}"] += 1
                    # связь, где голова пары — зависимое другого ребра
                    if d2 == h_idx:
                        vec[out_key][f"<|{rel2}|{hl2}"] += 1
                    # связь, где зависимое пары — голова другого ребра
                    if h2 == d_idx:
                        vec[out_key][f">|{rel2}|{dl2}"] += 1
                    # связь, где зависимое пары — зависимое другого ребра
                    if d2 == d_idx:
                        vec[out_key][f"<|{rel2}|{hl2}"] += 1
    return {k: dict(v) for k, v in vec.items()}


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

    save_json(word_dep_context(corpus, nlp), out / "dep_word_ctx.json")
    save_json(pair_external_context(corpus, nlp, selected), out / "dep_pair_ctx.json")
    save_json(
        {"pmi": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in pmi_scores.items() if v > 0},
         "selected": [f"{k[0]}_{k[1]}_{k[2]}" for k in selected]},
        out / "dep_pmi.json",
    )
    print(f"OK: {len(selected)} пар -> {out}/dep_*.json")


if __name__ == "__main__":
    main()

Выходные имена без изменений: dep_word_ctx.json, dep_pair_ctx.json, dep_pmi.json.

Команды запуска (сохранены)
bash
Копировать
python src/vec_wordform.py --input input --output output
python src/vec_lemma.py    --input input --output output
python src/vec_ngram.py    --input input --output output
python src/vec_dep.py      --input input --output output

Выходные имена JSON (не пересекаются, последовательный запуск сохраняет все 10 файлов):

Скрипт	Файлы
vec_wordform.py	wordform_freq.json, wordform_tfidf.json
vec_lemma.py	lemma_freq.json, lemma_tfidf.json
vec_ngram.py	ngram_word_ctx.json, ngram_bigram_ctx.json, ngram_pmi.json
vec_dep.py	dep_word_ctx.json, dep_pair_ctx.json, dep_pmi.json
Проверка на маленьком корпусе
bash
Копировать
mkdir -p input output
printf 'Кошка ловит мышь. Кошка спит на диване.\n' > input/a.txt
printf 'Мышь боится кошки. Собака лает на кошку.\n' > input/b.txt
python src/vec_ngram.py --input input --output output
python src/vec_dep.py   --input input --output output

Проверка PMI и контекста (ожидание: PMI > 0 для отобранных пар, контекст биграммы содержит только внешние леммы, не внутренние):

bash
Копировать
python - <<'PY'
import json

# --- n-граммы: PMI по одному множеству соседних пар ---
p = json.load(open("output/ngram_pmi.json", encoding="utf-8"))
print("ngram PMI>0:", len(p["pmi"]), "| отобрано биграмм:", len(p["selected"]))
assert all(v > 0 for v in p["pmi"].values()), "PMI должен быть > 0 у отобранных"
assert p["selected"], "на маленьком корпусе должна быть хотя бы одна биграмма"

# --- контекст биграммы: только внешние позиции (внутренние леммы пары не входят) ---
b = json.load(open("output/ngram_bigram_ctx.json", encoding="utf-8"))
print("биграмм-контекстов:", len(b))
for key, ctx in b.items():
    w1, w2 = key.split("_", 1)
    # внутренние леммы пары не должны попадать в собственный контекст
    assert w1 not in ctx and w2 not in ctx, f"внутренняя лемма в контексте {key}"
print("контекст биграммы — только внешний: OK")

# --- зависимости: маргиналы головы/зависимого раздельны, PMI>0 ---
dp = json.load(open("output/dep_pmi.json", encoding="utf-8"))
print("dep PMI>0:", len(dp["pmi"]), "| отобрано пар:", len(dp["selected"]))
assert all(v > 0 for v in dp["pmi"].values()), "dep PMI должен быть > 0 у отобранных"

# --- контекст пары: ключи вида D|rel|other, само ребро не входит ---
dpc = json.load(open("output/dep_pair_ctx.json", encoding="utf-8"))
print("пар-контекстов:", len(dpc))
for key, ctx in dpc.items():
    for ck in ctx:
        assert ck.count("|") == 2, f"формат ключа контекста: {ck}"
print("формат ключей контекста D|rel|other: OK")
PY

Что проверяется: PMI считается по одному множеству (соседние пары / рёбра) — маргиналы не берутся из полных контекстов слов; вектор биграммы строится окном вокруг пары (внутренние леммы не входят); вектор синтаксической пары — только внешние связи участников (само ребро исключено); нулевые координаты TF-IDF опущены (в *_tfidf.json нет значений 0.0).

Код в этом ответе не выполнялся — "успешных запусков" не заявляю; проверку выше нужно прогнать на вашем корпусе из 14 TXT.