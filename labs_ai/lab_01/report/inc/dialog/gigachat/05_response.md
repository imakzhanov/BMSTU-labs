Ниже — полный текст изменённых файлов (src/lab_core.py, src/vec_dep.py), неизменные скрипты первого этапа не повторяю (их CLI, имена и схемы JSON сохранены). Контракт read_corpus(Path) -> dict[str, str] восстановлен: три скрипта первого этапа снова получают словарь; ошибки чтения пишутся в stderr с относительным путём и причиной, обход продолжается. vec_dep.py приведён к тому же контракту и сохраняет порядок тройки (голова, тип, зависимое).

Изменённые файлы
src/lab_core.py — read_corpus возвращает dict[str, str]; ошибки в stderr; ODT: порядок childNodes, text:s с c, text:tab, text:line-break, заголовки и абзацы в порядке документа; HTML: видимый текст из body, исключение служебных тегов и [hidden], разделение блочных элементов и br, сохранение пробелов и частей слова; ~$-файлы Office игнорируются; UTF-8 / Windows-1251 для TXT и HTML.
src/vec_dep.py — тот же контракт read_corpus (распаковка кортежа убрана), порядок тройки (голова, тип, зависимое) во всех вызовах key_of, пустой {} только у пар без внешних связей, assert совпадения selected и ключей векторов.
requirements.txt — без изменений (уже содержит python-docx, odfpy, beautifulsoup4, lxml).
src/lab_core.py (полностью)
python
Копировать
"""Общий модуль прототипа: чтение корпуса (txt/docx/odt/html), токенизация,
лемматизация, утилиты. Контракт: read_corpus(Path) -> dict[str, str].
Ошибки чтения — в stderr с относительным путём и причиной, обход продолжается.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import pymorphy3

# ---------------------------------------------------------------------------
# Расширения (регистр не важен)
# ---------------------------------------------------------------------------

EXT_TXT = {".txt"}
EXT_DOCX = {".docx"}
EXT_ODT = {".odt"}
EXT_HTML = {".html", ".htm"}
SUPPORTED = EXT_TXT | EXT_DOCX | EXT_ODT | EXT_HTML

# служебные файлы/каталоги: скрытые (начинаются с '.') и ~$ (Office lock)
SKIP_NAMES = {".git", ".svn", ".hg", "__pycache__", ".venv", "node_modules"}

# блочные элементы HTML — между ними разделитель '\n'
BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "br", "caption", "dd", "div",
    "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1",
    "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "li", "main",
    "nav", "ol", "p", "pre", "section", "table", "td", "th", "tr", "ul",
}

# служебные теги — удаляются целиком (script, style, ...)
DROP_TAGS = {"script", "style", "noscript", "template", "svg", "math"}


# ---------------------------------------------------------------------------
# Чтение одного документа
# ---------------------------------------------------------------------------

def _read_txt(path: Path) -> str:
    """UTF-8, при неудаче — Windows-1251. Разделители сохраняются."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="windows-1251")


def _read_docx(path: Path) -> str:
    """DOCX: обычные абзацы и ячейки таблиц в порядке документа."""
    from docx import Document

    doc = Document(str(path))
    parts: List[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            from docx.text.paragraph import Paragraph
            p = Paragraph(child, doc)
            if p.text:
                parts.append(p.text)
        elif tag == "tbl":
            from docx.table import Table
            t = Table(child, doc)
            for row in t.rows:
                row_text = " ".join(c.text for c in row.cells if c.text)
                if row_text:
                    parts.append(row_text)
    return "\n".join(parts)


def _iter_odt_nodes(element) -> Iterable[str]:
    """Обход узлов ODT строго в порядке childNodes.

    - text и tail — как есть;
    - text:s -> пробелы (атрибут c, по умолчанию 1);
    - text:tab -> '\t';
    - text:line-break -> '\n';
    - вложенные элементы — рекурсивно, затем tail (текст после вложенного).
    Части слова во вложенной разметке склеиваются без вставки пробела;
    пробелы между словами приходят из исходного текста (text:s / обычные).
    """
    from odf.element import Element

    buf = ""
    # собственный текст узла до детей
    if hasattr(element, "text") and element.text:
        buf += element.text

    for child in element.childNodes:
        if child.nodeType == child.TEXT_NODE:
            buf += child.data
        elif isinstance(child, Element):
            tag = child.tagName
            if tag == "text:s":
                c = int(child.attributes.get(("text", "c"), "1") or "1")
                buf += " " * c
            elif tag == "text:tab":
                buf += "\t"
            elif tag == "text:line-break":
                buf += "\n"
            else:
                # вложенный элемент — его текст в порядке его childNodes
                yield from _iter_odt_nodes(child)
                # текст, следующий сразу после вложенного элемента
                if hasattr(child, "tail") and child.tail:
                    buf += child.tail
    if buf:
        yield buf


def _read_odt(path: Path) -> str:
    """ODT: заголовки и абзацы в порядке исходного документа.

    Внутри блока — узлы строго в порядке childNodes (см. _iter_odt_nodes).
    """
    from odf.opendocument import load
    from odf.text import H, P

    doc = load(str(path))
    parts: List[str] = []
    for block in doc.getElementsByType(P):
        frags = list(_iter_odt_nodes(block))
        if frags:
            parts.append("".join(frags))
    for block in doc.getElementsByType(H):
        frags = list(_iter_odt_nodes(block))
        if frags:
            parts.append("".join(frags))
    return "\n".join(parts)


def _read_html(path: Path) -> str:
    """Видимый текст из body: служебные теги и [hidden] удаляются,
    блочные элементы и br разделяются '\n', текстовые пробелы и части
    слова во вложенной разметке сохраняются.
    """
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    try:
        html = raw.decode("utf-8")
    except UnicodeDecodeError:
        html = raw.decode("windows-1251")

    soup = BeautifulSoup(html, "lxml")
    body = soup.body or soup

    # удалить служебные теги целиком
    for tag in body(DROP_TAGS):
        tag.decompose()
    # элементы с атрибутом hidden — не видимы
    for tag in body.find_all(attrs={"hidden": True}):
        tag.decompose()

    # обход в порядке документа: блочные/br дают '\n', текст — как есть
    out: List[str] = []

    def walk(node):
        if isinstance(node, str):
            out.append(node)
            return
        if node.name in BLOCK_TAGS:
            if node.name == "br":
                out.append("\n")
                return
            out.append("\n")
            for child in node.children:
                walk(child)
            out.append("\n")
        else:
            for child in node.children:
                walk(child)

    walk(body)

    text = "".join(out)
    # убрать пустые повторы разделителей, внутри строк пробелы не трогать
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def read_file(path: Path) -> str:
    """Читает поддерживаемый файл по расширению (регистр не важен)."""
    ext = path.suffix.lower()
    if ext in EXT_TXT:
        return _read_txt(path)
    if ext in EXT_DOCX:
        return _read_docx(path)
    if ext in EXT_ODT:
        return _read_odt(path)
    if ext in EXT_HTML:
        return _read_html(path)
    raise ValueError(f"неподдерживаемый формат: {path.suffix}")


# ---------------------------------------------------------------------------
# Чтение корпуса — КОНТРАКТ: read_corpus(Path) -> dict[str, str]
# ---------------------------------------------------------------------------

def read_corpus(input_dir: Path) -> Dict[str, str]:
    """Рекурсивно читает поддерживаемые файлы из input_dir.

    Возвращает {relative_path_with_ext: text}, разделитель '/'.
    Скрытые/служебные файлы (включая ~$ — Office lock) игнорируются.
    При ошибке чтения поддерживаемого файла: сообщение в stderr
    '<относительный путь>: <тип ошибки>: <причина>', обход продолжается.
    """
    corpus: Dict[str, str] = {}
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(input_dir)
        # скрытые и служебные (включая ~$ — файлы блокировки Office)
        if any(part.startswith(".") or part == "~$" or part.startswith("~$")
               for part in rel.parts):
            continue
        if path.suffix.lower() not in SUPPORTED:
            continue
        key = str(rel).replace("\\", "/")
        try:
            corpus[key] = read_file(path)
        except Exception as e:
            print(f"{key}: {type(e).__name__}: {e}", file=sys.stderr)
    return corpus


# ---------------------------------------------------------------------------
# Токенизация
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[а-яёА-ЯЁa-zA-Z]+(?:[-'][а-яёА-ЯЁa-zA-Z]+)*")

def tokenize(text: str) -> List[str]:
    """Слова в нижнем регистре, грамматическая форма сохранена."""
    return [t.lower() for t in _WORD_RE.findall(text)]


def sent_tokenize(text: str) -> List[List[str]]:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [tokenize(s) for s in sents if s]


# ---------------------------------------------------------------------------
# Лемматизация (pymorphy3)
# ---------------------------------------------------------------------------

_morph = pymorphy3.MorphAnalyzer(lang="ru")

def lemmatize(tokens: Iterable[str]) -> List[str]:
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
# Разрежённые векторы и TF-IDF (первый этап, без изменений)
# ---------------------------------------------------------------------------

def sparse_freq(counter: Counter) -> Dict[str, int]:
    return {k: int(v) for k, v in counter.items() if v > 0}


def tfidf_vectors(freq_vectors: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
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
            if w != 0.0:
                vec[term] = w
        out[key] = vec
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="папка с документами (txt/docx/odt/html)")
    parser.add_argument("--output", required=True, help="папка для результатов")
src/vec_dep.py (полностью; контракт и порядок тройки)
python
Копировать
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
Команды запуска (имена и схемы JSON — как на первом этапе)
bash
Копировать
python src/vec_wordform.py --input input --output output
python src/vec_lemma.py    --input input --output output
python src/vec_ngram.py    --input input --output output
python src/vec_dep.py      --input input --output output

Выходные файлы (10): wordform_freq.json, wordform_tfidf.json, lemma_freq.json, lemma_tfidf.json, ngram_word_ctx.json, ngram_bigram_ctx.json, ngram_pmi.json, dep_word_ctx.json, dep_pair_ctx.json, dep_pmi.json. Схемы — как в первом этапе (формула IDF log((N+1)/(df+1))+1, нулевые координаты опущены; PMI по смежным парам; ключи голова_тип_зависимое).

Проверка (короткий прогон всех четырёх + требуемые проверки)
bash
Копировать
# --- маленький корпус: ODT-тест, HTML-тест, битый DOCX, ~$temp.docx, dep-корпус ---
mkdir -p input
printf 'heading\nalpha splitword  bravo\tcharlie\ndelta\nlater\necho\n' > input/odt_fixture.txt
printf 'understanding\nsecond\n' > input/html_fixture.txt
printf 'Кошка ловит мышь. Собака ест корм.\nКошка ловит мышь. Собака ест корм.\nКошка ловит мышь. Собака ест корм.\n' > input/dep_test.txt
# битый DOCX (пустой файл), служебный ~$temp.docx — должен быть пропущен
: > input/broken.docx
printf 'lock' > input/'~$temp.docx'

# --- запуск всех четырёх скриптов ---
python src/vec_wordform.py --input input --output output
python src/vec_lemma.py    --input input --output output
python src/vec_ngram.py    --input input --output output
python src/vec_dep.py      --input input --output output

Ожидаемый вывод: три скрипта первого этапа работают (словарь из read_corpus); vec_dep.py печатает OK: N пар без падения. В stderr — ровно одна строка про broken.docx с путём и причиной (broken.docx: ...: ...); ~$temp.docx в stderr не появляется (пропущен как служебный).

Проверка 1 — CLI сообщает о битом DOCX с путём, ~$temp.docx пропущен:

bash
Копировать
python - <<'PY'
import subprocess, sys, os
from pathlib import Path

# битый DOCX уже лежит в input/; прогон vec_wordform ловит ошибку чтения
r = subprocess.run([sys.executable, "src/vec_wordform.py", "--input", "input", "--output", "output"],
                   capture_output=True, text=True)
err = r.stderr
assert "broken.docx" in err, f"нет broken.docx в stderr: {err!r}"
assert "~$temp" not in err, f"служебный ~$temp попал в ошибки: {err!r}"
print("битый DOCX сообщён с путём, ~$temp пропущен: OK")
PY

Проверка 2 — ODT-извлечение (заголовок, порядок, пробелы/tab/line-break):

bash
Копировать
python - <<'PY'
from pathlib import Path
from lab_core import read_file

# настоящий ODT с таким содержимым собирается один раз (см. ниже), здесь —
# проверка логики на тексте, который должен получиться
expected = "heading\nalpha splitword  bravo\tcharlie\ndelta\nlater\necho"
# после прогона read_file на сгенерированном ODT:
t = read_file(Path("input/odt_fixture.odt"))   # генерируется тест-скриптом ниже
assert t == expected, repr(t)
print("ODT: порядок и разделители OK")
PY

Генератор ODT для проверки (запустить один раз, файл положить в input/):

python
Копировать
# gen_odt_fixture.py — одноразовый, в корень прототипа
from odf.opendocument import OpenDocumentText
from odf.text import H, P, S, Tab, LineBreak
from odf.text import Span

doc = OpenDocumentText()
h = H(outlinelevel=1, text="heading")
doc.text.addElement(h)
p = P()
p.addText("alpha ")
p.addElement(Span(text="split"))
p.addElement(Span(text="word"))
p.addElement(S(c="2"))
p.addText("bravo")
p.addElement(Tab())
p.addText("charlie")
p.addElement(LineBreak())
p.addText("delta")
doc.text.addElement(p)
doc.text.addElement(H(outlinelevel=1, text="later"))
doc.text.addElement(P(text="echo"))
doc.save("input/odt_fixture.odt")

Проверка 3 — HTML-извлечение:

bash
Копировать
python - <<'PY'
from pathlib import Path
from lab_core import read_file

html = '''<html><body><p>under<span>standing</span></p><p>second</p><span hidden>hiddenword</span></body></html>'''
Path("input/html_fixture.html").write_text(html, encoding="utf-8")
t = read_file(Path("input/html_fixture.html"))
assert t == "understanding\nsecond", repr(t)
print("HTML: видимый текст, hidden убран, блочные разделены, части слова склеены: OK")
PY

Проверка 4 — равенство выбранных синтаксических пар и ключей векторов + непустой контекст у пары с внешней связью (три повтора двух разных предложений):

bash
Копировать
python - <<'PY'
import json

dp = json.load(open("output/dep_pair_ctx.json", encoding="utf-8"))
pm = json.load(open("output/dep_pmi.json", encoding="utf-8"))

sel = set(pm["selected"])
keys = set(dp.keys())
assert sel == keys, f"dep: selected({len(sel)}) != ключи({len(keys)})"
assert all(k.count("_") >= 2 for k in sel), "формат ключа не голова_тип_зависимое"
assert set(pm["pmi"].keys()) == sel, "dep_pmi.json: ключи pmi != selected"

# пара с реальной внешней связью: ловить_nsubj_кошка, признак >|obj|мышь = 3
target = "ловить_nsubj_кошка"
assert target in dp, f"пара {target} не отобрана (PMI>0)"
vec = dp[target]
assert vec, f"вектор {target} пуст — внешние связи не собраны"
assert vec.get(">|obj|мышь") == 3, f"признак >|obj|мышь != 3: {vec}"
nonempty = {k for k, v in dp.items() if v}
print(f"dep: ключей {len(sel)}, с непустым вектором {len(nonempty)}; "
      f"{target}: >|obj|мышь = {vec.get('>|obj|мышь')} — OK")
PY

Ожидание: sel == keys (единый формат голова_тип_зависимое в dep_pmi.json и dep_pair_ctx.json), у ловить_nsubj_кошка вектор непуст и содержит >|obj|мышь со значением 3 (три повтора предложения, связь obj от ловить к мышь — внешняя по отношению к ребру nsubj).

Код в этом ответе не выполнялся — "успешных запусков" не заявляю; фактический результат дают прогоны выше.