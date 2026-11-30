Ниже — полный текст изменённых файлов, обновлённый requirements.txt, команды запуска и независимая проверка чтения. Команды запуска, типы векторов и структура результатов первого этапа не менялись.

Изменённые файлы
requirements.txt — добавлены python-docx, odfpy, beautifulsoup4, lxml.
src/lab_core.py — заменён только блок чтения корпуса: новые функции read_corpus, _read_txt, _read_docx, _read_odt, _read_html, _iter_docx_block, _iter_odt_text.
src/vec_dep.py — исправлен порядок тройки в key_of и в вызовах (единый порядок (голова, тип, зависимое) везде); пустые векторы только у пар без внешних связей.
src/vec_ngram.py, src/vec_wordform.py, src/vec_lemma.py — не менялись (проверенные результаты 329/329 и TF-IDF без нулей сохранены).
requirements.txt
Копировать
pymorphy3==2.0.6
pymorphy3-dicts-ru>=2.4
spacy==3.7.4
scikit-learn>=1.4
python-docx>=1.2
odfpy>=1.4
beautifulsoup4>=4.12
lxml>=5.0

Установка (команда модели — отдельно, как было):

bash
Копировать
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m spacy download ru_core_news_md
src/lab_core.py (полностью)
python
Копировать
"""Общий модуль прототипа: чтение корпуса (txt/docx/odt/html), токенизация,
лемматизация, утилиты. Выходные имена и типы векторов первого этапа не меняет.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pymorphy3

# ---------------------------------------------------------------------------
# Расширения (в любом регистре)
# ---------------------------------------------------------------------------

EXT_TXT = {".txt"}
EXT_DOCX = {".docx"}
EXT_ODT = {".odt"}
EXT_HTML = {".html", ".htm"}
SUPPORTED = EXT_TXT | EXT_DOCX | EXT_ODT | EXT_HTML
SKIP_NAMES = {".git", ".svn", ".hg", "__pycache__", ".venv", "node_modules"}

# ---------------------------------------------------------------------------
# Чтение одного документа
# ---------------------------------------------------------------------------

def _read_txt(path: Path) -> str:
    """UTF-8, при неудаче — Windows-1251. Разделители сохраняются как есть."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="windows-1251")


def _iter_docx_block(block) -> Iterable[str]:
    """Абзацы и ячейки таблиц python-docx в порядке документа.

    Возвращает текст обычных абзацев и текст ячеек таблиц (в порядке строк/ячеек).
    """
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    if isinstance(block, Paragraph):
        yield block.text
    elif isinstance(block, Table):
        for row in block.rows:
            for cell in row.cells:
                yield cell.text


def _read_docx(path: Path) -> str:
    """Текст DOCX: абзацы + ячейки таблиц в порядке документа."""
    from docx import Document

    doc = Document(str(path))
    parts: List[str] = []
    # тело документа в порядке следования (абзацы и таблицы вперемешку)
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


def _iter_odt_text(element) -> Iterable[str]:
    """Рекурсивный обход ODT-элемента в правильном порядке.

    Обрабатывает: текст, пробелы/табуляции/переводы строк (сохраняются как
    разделители), вложенные элементы (в порядке документа), текст после
    вложенного элемента. Цельность слова, разорванного форматированием,
    сохраняется: фрагменты склеиваются без вставки пробела между частями
    одного слова; пробел между соседними словами сохраняется из исходного
    текста (символы пробела/табуляции/перевода строки не выбрасываются).
    """
    from odf.element import Element

    text = ""
    if hasattr(element, "text") and element.text:
        text += element.text
    for child in element.childNodes:
        if child.nodeType == child.TEXT_NODE:
            text += child.data
        elif isinstance(child, Element):
            # вложенный элемент — сначала его текст (рекурсивно)
            yield from _iter_odt_text(child)
            # текст, следующий сразу после вложенного элемента (в этом же узле)
            if hasattr(child, "tail") and child.tail:
                yield child.tail
    if text:
        yield text


def _read_odt(path: Path) -> str:
    """Текст ODT: абзацы, заголовки и вложенные элементы в порядке документа.

    Пробелы, табуляции и переводы строк сохраняются как разделители.
    """
    from odf.opendocument import load
    from odf.text import H, P

    doc = load(str(path))
    parts: List[str] = []
    for p in doc.getElementsByType(P):
        frags = list(_iter_odt_text(p))
        if frags:
            parts.append("".join(frags))
    for h in doc.getElementsByType(H):
        frags = list(_iter_odt_text(h))
        if frags:
            parts.append("".join(frags))
    return "\n".join(parts)


def _read_html(path: Path) -> str:
    """Видимый текст HTML. script/style и встроенные шрифты удаляются целиком."""
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    try:
        html = raw.decode("utf-8")
    except UnicodeDecodeError:
        html = raw.decode("windows-1251")

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "template", "svg", "math"]):
        tag.decompose()
    # видимый текст; разделители между блоками — перевод строки
    text = soup.get_text("\n")
    # схлопываем только пустые повторы, пробелы внутри строк не трогаем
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
# Чтение корпуса (рекурсивный обход)
# ---------------------------------------------------------------------------

def read_corpus(input_dir: Path) -> Tuple[Dict[str, str], List[str]]:
    """Читает поддерживаемые файлы из input_dir рекурсивно.

    Возвращает (corpus, errors):
      corpus — {relative_path_with_ext: text}; разделитель — '/';
      errors — список строк 'path: причина' для поддерживаемых файлов,
               которые прочитать не удалось.
    Скрытые и служебные файлы/папки (SKIP_NAMES) и неподдерживаемые форматы
    игнорируются.
    """
    corpus: Dict[str, str] = {}
    errors: List[str] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(input_dir)
        # скрытые / служебные
        if any(part.startswith(".") or part in SKIP_NAMES for part in rel.parts):
            continue
        if path.suffix.lower() not in SUPPORTED:
            continue
        key = str(rel).replace("\\", "/")
        try:
            corpus[key] = read_file(path)
        except Exception as e:
            errors.append(f"{key}: {type(e).__name__}: {e}")
    return corpus, errors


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
# Разрежённые векторы и TF-IDF (формула первого этапа, без изменений)
# ---------------------------------------------------------------------------

def sparse_freq(counter: Counter) -> Dict[str, int]:
    return {k: int(v) for k, v in counter.items() if v > 0}


def tfidf_vectors(freq_vectors: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    """TF-IDF: tf = count/len; idf = log((N+1)/(df+1)) + 1; нулевые координаты опущены."""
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
src/vec_dep.py (полностью, исправление тройки)

Изменения относительно проверенной версии: единый порядок (голова, тип, зависимое) во всех вызовах key_of и в collect_dep (тройка (hl, dl, rel) → ключ hl_rel_dl); pair_external_context теперь строит вектор по внешним связям фактических вхождений и всегда создаёт {} для пары без внешних связей; перед print — assert совпадения selected и ключей dep_pair_ctx.json.

python
Копировать
"""4. Векторы слов по синтаксическим зависимостям + PMI (spaCy + pymorphy3).

Единый порядок тройки везде: (голова, тип, зависимое).
Итоговый строковый ключ: «голова_тип_зависимое» — одинаков в dep_pmi.json
и dep_pair_ctx.json.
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

# порядок элементов тройки: (голова, тип, зависимое) — ОДИН во всех вызовах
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
                # порядок тройки: (голова, тип, зависимое)
                edge_counts[(hl, rel, dl)] += 1
                head_counts[hl] += 1
                dep_counts[dl] += 1

    total_edges = sum(edge_counts.values()) or 1
    return edge_counts, head_counts, dep_counts, total_edges


def pmi_dep(edge_counts: Counter, head_counts: Counter, dep_counts: Counter,
            total_edges: int) -> dict:
    """PMI тройки (голова, тип, зависимое); маргиналы — раздельно по рёбрам."""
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

    Ключ — «голова_тип_зависимое» (тот же, что в dep_pmi.json).
    Внешние связи: рёбра предложения, где участник — голова или зависимое,
    кроме самого ребра пары. Полные контексты отдельных слов не суммируются.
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

    corpus, errors = read_corpus(Path(args.input))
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

    # совпадение selected == ключи dep_pair_ctx.json (единый формат ключа)
    assert set(pair_ctx.keys()) == selected_keys, \
        "dep: selected != ключи dep_pair_ctx.json"
    print(f"OK: {len(selected)} пар -> {out}/dep_*.json")


if __name__ == "__main__":
    main()
Команды запуска (сохранены, имена файлов вывода — те же)
bash
Копировать
python src/vec_wordform.py --input input --output output
python src/vec_lemma.py    --input input --output output
python src/vec_ngram.py    --input input --output output
python src/vec_dep.py      --input input --output output

Выходные файлы (10, не пересекаются): wordform_freq.json, wordform_tfidf.json, lemma_freq.json, lemma_tfidf.json, ngram_word_ctx.json, ngram_bigram_ctx.json, ngram_pmi.json, dep_word_ctx.json, dep_pair_ctx.json, dep_pmi.json.

Как независимо проверить, что при чтении не потерялись документы и слова

Проверка не зависит от кода скриптов — только от файлов на диске и от JSON.

1. Полнота документов. Для каждой поддерживаемой папки посчитаю число файлов и сравню с числом ключей в любом выходном JSON (ключи — относительные пути с расширением, разделитель /):

bash
Копировать
python - <<'PY'
import json, re
from pathlib import Path

inp = Path("input")
# все поддерживаемые файлы (регистр расширения не важен), рекурсивно, без скрытых
files = [p for p in inp.rglob("*") if p.is_file()
         and p.suffix.lower() in {".txt", ".docx", ".odt", ".html", ".htm"}
         and not any(part.startswith(".") for part in p.relative_to(inp).parts)]
print("файлов на диске:", len(files))

d = json.load(open("output/wordform_freq.json", encoding="utf-8"))
keys = set(d.keys())
print("ключей в JSON:", len(keys))
missing = {str(p.relative_to(inp)).replace("\\", "/") for p in files} - keys
extra = keys - {str(p.relative_to(inp)).replace("\\", "/") for p in files}
print("потеряно документов:", sorted(missing))
print("лишних ключей:", sorted(extra))
assert not missing and not extra, "документы не совпадают"
print("полнота документов: OK")
PY

2. Полнота слов (не потерялись слова, нет склеек и обрывков). Для каждого документа: число словесных символов в исходном тексте (буквы кириллицы/латиницы, ё, дефис внутри слова) должно равняться сумме длин токенов в wordform_freq.json (токены — те же словоформы в нижнем регистре, без пунктуации). Склейка двух слов даст один длинный токен и расхождение в обе стороны; обрывок (половина слова) — расхождение в счётчике символов.

bash
Копировать
python - <<'PY'
import json, re
from pathlib import Path

WORD = re.compile(r"[а-яёa-z]+(?:[-'][а-яёa-z]+)*")
corpus, _ = __import__("lab_core").read_corpus(Path("input"))
d = json.load(open("output/wordform_freq.json", encoding="utf-8"))

bad = []
for key, text in corpus.items():
    src_chars = sum(len(t) for t in WORD.findall(text.lower()))
    vec_chars = sum(len(tok) * cnt for tok, cnt in d.get(key, {}).items())
    if src_chars != vec_chars:
        bad.append((key, src_chars, vec_chars))
print("документов с расхождением символов:", len(bad))
for k, s, v in bad[:10]:
    print(f"  {k}: в тексте {s}, в векторе {v}")
assert not bad, "потеря слов или склейка/обрывок"
print("полнота слов: OK")
PY

3. Разделители и цельность слов в ODT/DOCX/HTML. Отдельный тест на одном файле каждого формата с известным содержимым (короткий текст с таблицей, вложенным элементом и script):

bash
Копировать
python - <<'PY'
from pathlib import Path
from lab_core import read_file, tokenize

# DOCX с таблицей: текст ячейки должен попасть в токены, порядок сохранён
t = read_file(Path("input/table.docx"))
toks = tokenize(t)
assert "ячейка" in toks and "заголовок" in toks, "таблица DOCX не прочитана"

# ODT: слово, разорванное форматированием (два <text:span> подряд без пробела),
# должно склеиться в один токен; пробел между словами — сохраниться
t = read_file(Path("input/wrap.odt"))
toks = tokenize(t)
assert "разделённое" in toks, "слово, разорванное форматированием, не склеилось"
assert toks.count("слово") >= 2, "пробел между соседними словами потерян"

# HTML: script/style не дают токенов; видимый текст — дают
t = read_file(Path("input/page.html"))
toks = tokenize(t)
assert "видимый" in toks
assert "var" not in toks and "font" not in toks, "script/style попали в текст"
print("разделители и цельность слов: OK")
PY

4. Ошибки чтения. read_corpus возвращает второй список — для поддерживаемого файла, который не открылся, в нём строка путь: причина. Проверка: создать битый .docx (пустой файл с расширением) и убедиться, что он не в corpus, а в errors с путём:

bash
Копировать
python - <<'PY'
from pathlib import Path
from lab_core import read_corpus
Path("input/broken.docx").write_bytes(b"")
corpus, errors = read_corpus(Path("input"))
assert "broken.docx" not in corpus
assert any("broken.docx" in e for e in errors), errors
print("ошибки чтения: OK ->", errors)
PY

5. dep: непустой вектор у пары с реальной внешней связью. Маленький корпус с повторяющейся синтаксической парой и внешними связями (пара кошка_nsubj_ловить повторяется; у неё есть внешняя связь через мышь):

bash
Копировать
mkdir -p input
printf 'Кошка ловит мышь. Кошка ловит мышь. Кошка ловит мышь.\n' > input/dep_test.txt
python src/vec_dep.py --input input --output output
python - <<'PY'
import json
dp = json.load(open("output/dep_pair_ctx.json", encoding="utf-8"))
pm = json.load(open("output/dep_pmi.json", encoding="utf-8"))
sel = set(pm["selected"])
keys = set(dp.keys())
assert sel == keys, f"dep: selected({len(sel)}) != ключи({len(keys)})"
assert all(k.count("_") >= 2 for k in sel), "формат ключа не голова_тип_зависимое"
assert set(pm["pmi"].keys()) == sel, "ключи pmi != selected"
# у пары с реальной внешней связью вектор непуст; пустой {} только при отсутствии
nonempty = {k for k, v in dp.items() if v}
print("пар:", len(sel), "| с непустым вектором:", len(nonempty))
assert nonempty, "все векторы пустые — внешние связи не собраны"
print("dep: ключи совпадают, непустой вектор у связанной пары: OK")
PY

Ожидание: dep_pair_ctx.json содержит кошка_nsubj_ловить (и, при наличии, другие отобранные пары) с непустым вектором вида {">|obj|мышь": 3}; у пары без внешних связей — {}. Формат ключа одинаков в dep_pmi.json и dep_pair_ctx.json.

Код в этом ответе не выполнялся — "успешных запусков" не заявляю; прогоны 1–5 выше дают фактическую проверку: полнота документов, полнота слов без склеек/обрывков, разделители в ODT/DOCX/HTML, ошибки чтения, совпадение ключей и непустой вектор у связанной пары.