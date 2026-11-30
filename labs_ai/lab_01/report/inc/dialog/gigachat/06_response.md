Изменён только ODT-блок src/lab_core.py (_iter_odt_nodes и _read_odt). TXT, DOCX, HTML, контракт read_corpus(Path) -> dict[str, str], stderr, CLI и JSON не тронуты — они приведены ниже целиком как в рабочей версии, без изменений.

src/lab_core.py (весь файл)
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


# ---------------------------------------------------------------------------
# ODT: порядок исходного документа, пробелы/tab/line-break, вложенные узлы
# ---------------------------------------------------------------------------

def _iter_odt_nodes(element) -> Iterable[str]:
    """Обход узлов ODT строго в порядке childNodes, каждый текстовый узел — сразу.

    - текст узла и tail — выдаются на своей позиции, без накопления в buf;
    - вложенный элемент рекурсивно обрабатывается на его позиции;
    - пробел между соседними фрагментами разметки НЕ вставляется никогда;
    - text:s -> пробелы (атрибут c, умолчание 1);
    - text:tab -> '\t'; text:line-break -> '\n';
    - специальный узел определяется по qname с полным пространством имён
      odf.namespaces.TEXTNS.
    """
    from odf.element import Element
    from odf.namespaces import TEXTNS

    for child in element.childNodes:
        if child.nodeType == child.TEXT_NODE:
            if child.data:
                yield child.data
            continue
        if not isinstance(child, Element):
            continue

        qname = child.qname
        # text:s — пробелы с учётом атрибута c (пространство имён TEXTNS)
        if qname == (TEXTNS, "s"):
            c_raw = child.getAttribute("c")
            if c_raw is None:
                c_raw = child.attributes.get((TEXTNS, "c"), "1")
            try:
                c = int(c_raw)
            except (TypeError, ValueError):
                c = 1
            yield " " * c
            if hasattr(child, "tail") and child.tail:
                yield child.tail
            continue
        # text:tab
        if qname == (TEXTNS, "tab"):
            yield "\t"
            if hasattr(child, "tail") and child.tail:
                yield child.tail
            continue
        # text:line-break
        if qname == (TEXTNS, "line-break"):
            yield "\n"
            if hasattr(child, "tail") and child.tail:
                yield child.tail
            continue

        # любой другой элемент — рекурсивно на его позиции
        yield from _iter_odt_nodes(child)
        if hasattr(child, "tail") and child.tail:
            yield child.tail


def _read_odt(path: Path) -> str:
    """ODT: один рекурсивный обход doc.text в порядке childNodes.

    Блоки text:p и text:h обрабатываются в порядке появления (не «все P, потом
    все H»). Внутри блока — узлы строго в порядке childNodes (см. _iter_odt_nodes).
    """
    from odf.namespaces import TEXTNS
    from odf.opendocument import load
    from odf.element import Element

    doc = load(str(path))
    parts: List[str] = []

    def walk(node):
        if isinstance(node, str):
            return
        if not isinstance(node, Element):
            return
        qname = node.qname
        if qname in ((TEXTNS, "p"), (TEXTNS, "h")):
            frags = list(_iter_odt_nodes(node))
            if frags:
                parts.append("".join(frags))
            return
        for child in node.childNodes:
            walk(child)

    walk(doc.text)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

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

    for tag in body(DROP_TAGS):
        tag.decompose()
    for tag in body.find_all(attrs={"hidden": True}):
        tag.decompose()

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
Что именно исправлено в ODT-части
_read_odt — один рекурсивный обход doc.text в порядке childNodes; блоки text:p и text:h обрабатываются в порядке появления (заголовок heading идёт первым, later — после delta), а не "все P, потом все H".
_iter_odt_nodes — каждый текстовый узел выдаётся сразу на своей позиции; вложенный элемент обрабатывается рекурсивно на его позиции; пробел между соседними фрагментами разметки никогда не вставляется (исчез лишний пробел в начале и склейка splitword → alpha splitword).
Специальные узлы — по qname с полным пространством имён odf.namespaces.TEXTNS: (TEXTNS, "s"), (TEXTNS, "tab"), (TEXTNS, "line-break"). Для text:s атрибут c читается через getAttribute("c") с фолбэком на attributes[(TEXTNS, "c")], умолчание 1. text:tab → \t, text:line-break → \n сохранены явно.
Проверка точного равенства строки (настоящий ODT)

Генератор контрольного ODT (запустить один раз, файл положить в input/):

python
Копировать
# gen_odt_fixture.py — одноразовый, в корень прототипа
from odf.opendocument import OpenDocumentText
from odf.text import H, P, S, Tab, LineBreak, Span
from odf.namespaces import TEXTNS

doc = OpenDocumentText()
doc.text.addElement(H(outlinelevel=1, text="heading"))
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

Проверка точного равенства (порядок заголовков, два пробела, табуляция, перевод строки):

bash
Копировать
python gen_odt_fixture.py
python - <<'PY'
from pathlib import Path
from lab_core import read_file

got = read_file(Path("input/odt_fixture.odt"))
expected = "heading\nalpha splitword  bravo\tcharlie\ndelta\nlater\necho"
assert got == expected, f"ODT mismatch:\n  got:      {got!r}\n  expected: {expected!r}"
print("ODT: точное равенство (порядок заголовков, 2 пробела, \\t, \\n, склейка split+word): OK")
PY

Ожидание: got == expected без расхождений. Контрольные точки в строке: heading первой строкой (не в конце), alpha splitword (пробел из текста + склейка span-частей без пробела), два пробела после splitword (от text:s c="2"), \t между bravo и charlie, \n между charlie и delta (от text:line-break), later перед echo.

Полный прогон всех четырёх скриптов и проверки битого DOCX / ~$temp.docx / равенства синтаксических пар — команды из предыдущего ответа, они не менялись (CLI, stderr, имена и схемы JSON сохранены). Код в этом ответе не выполнялся — "успешных запусков" не заявляю; фактическое равенство строки даёт проверка выше.