Изменён только `src/common.py`. Скрипты, CLI, имена и схемы JSON не менялись.

---

## src/common.py (полный текст)

```python
# src/common.py
import json
import re
from pathlib import Path
from typing import Dict, List

import pymorphy3

_MORPH = pymorphy3.MorphAnalyzer()

_TOKEN_RE = re.compile(r"[а-яёa-z]+(?:-[а-яёa-z]+)*", re.IGNORECASE)

SUPPORTED_EXTENSIONS = {".txt", ".docx", ".odt", ".html", ".htm"}

# Блочные теги HTML — вокруг них ставим переводы строк
_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "details", "dialog", "dd",
    "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "li",
    "main", "nav", "ol", "p", "pre", "section", "table", "tbody", "thead",
    "tfoot", "tr", "td", "th", "ul", "caption",
}

_SKIP_TAGS = {"script", "style", "noscript", "template", "meta", "link", "title", "head"}


# ---------------------------------------------------------------------------
# Чтение корпуса
# ---------------------------------------------------------------------------

def _read_text_file(path: Path) -> str:
    """Читает TXT/HTML с UTF-8 или Windows-1251."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx(path: Path) -> str:
    """Извлекает абзацы и текст ячеек таблиц DOCX."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts: List[str] = []

    for block in doc.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text
            if text.strip():
                parts.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                cells = []
                seen = set()
                for cell in row.cells:
                    cid = id(cell._tc)
                    if cid in seen:
                        continue
                    seen.add(cid)
                    cells.append(" ".join(cell.text.split()))
                if any(cells):
                    parts.append(" | ".join(cells))

    return "\n".join(parts)


def _extract_odt(path: Path) -> str:
    """Извлекает текст ODT в правильном порядке, сохраняя разделители."""
    from odf.opendocument import load
    from odf import text as odf_text
    from odf.element import Element, Text

    doc = load(str(path))

    def walk(node) -> str:
        if isinstance(node, Text):
            return str(node)

        if not isinstance(node, Element):
            return ""

        tag = node.tagName
        if tag == "text:line-break":
            return "\n"
        if tag == "text:tab":
            return "\t"
        if tag == "text:s":
            count = node.getAttribute("c") or "1"
            try:
                return " " * int(count)
            except ValueError:
                return " "

        child_text = "".join(walk(child) for child in node.childNodes)

        if tag in ("text:p", "text:h"):
            return child_text + "\n"
        return child_text

    body = doc.text
    if body is None:
        return ""
    return walk(body).rstrip("\n")


# --- HTML ------------------------------------------------------------------

def _is_hidden(tag) -> bool:
    """Скрыт ли тег по атрибутам/стилю."""
    if tag.get("hidden") is not None:
        return True
    if tag.get("aria-hidden") == "true":
        return True
    style = (tag.get("style") or "").replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    return False


def _extract_html(path: Path) -> str:
    """
    Извлекает видимый текст body. Блочные теги и br дают переводы строк.
    Текстовые узлы сохраняют исходные пробелы; inline-теги не вставляют
    разделителей, поэтому слово, разорванное тегом, не склеивается с соседним
    и не рвётся. Скрытые поддеревья пропускаются на этапе обхода.
    """
    from bs4 import BeautifulSoup, Comment, NavigableString, Tag

    raw = _read_text_file(path)
    soup = BeautifulSoup(raw, "lxml")

    body = soup.body
    if body is None:
        # документ без body — берём корень
        body = soup

    out: List[str] = []

    def walk(node) -> None:
        if isinstance(node, Comment):
            return

        if isinstance(node, NavigableString):
            out.append(str(node))
            return

        if not isinstance(node, Tag):
            return

        name = node.name.lower() if node.name else ""

        # служебная разметка и поддеревья с hidden/aria-hidden/style
        if name in _SKIP_TAGS:
            return
        if _is_hidden(node):
            return

        if name == "br":
            out.append("\n")
            return

        is_block = name in _BLOCK_TAGS

        if is_block:
            out.append("\n")
        # дети обходятся в исходном порядке; удалённые ранее не встречаются,
        # потому что скрытые поддеревья пропускаем, не спускаясь в них
        for child in node.children:
            walk(child)
        if is_block:
            out.append("\n")

    walk(body)

    text = "".join(out)
    # нормализуем только края: внутренние пробелы и структуру не трогаем
    return text.strip("\n")


# ---------------------------------------------------------------------------
# Чтение корпуса с фильтрацией путей
# ---------------------------------------------------------------------------

def _path_has_skipped_component(rel_parts) -> bool:
    """True, если любой компонент пути начинается с '.' или '~$'."""
    for part in rel_parts:
        if part.startswith(".") or part.startswith("~$"):
            return True
    return False


def read_corpus(input_dir: str) -> Dict[str, str]:
    """
    Рекурсивно читает поддерживаемые файлы.
    Ключ — относительный путь от input_dir с исходным расширением, '/'.
    Расширения регистронезависимы. Пропускаются скрытые и служебные
    компоненты пути (начинаются с '.' или '~$').
    """
    root = Path(input_dir)
    docs: Dict[str, str] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        rel = path.relative_to(root)
        if _path_has_skipped_component(rel.parts):
            continue

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        rel_key = rel.as_posix()

        try:
            if ext == ".txt":
                text = _read_text_file(path)
            elif ext == ".docx":
                text = _extract_docx(path)
            elif ext == ".odt":
                text = _extract_odt(path)
            elif ext in (".html", ".htm"):
                text = _extract_html(path)
            else:
                continue
        except Exception as exc:
            print(f"[read error] {rel_key}: {type(exc).__name__}: {exc}")
            continue

        docs[rel_key] = text

    return docs


# ---------------------------------------------------------------------------
# Токенизация и лемматизация
# ---------------------------------------------------------------------------

def tokenize_wordforms(text: str) -> List[str]:
    """Словоформы в нижнем регистре, грамматическая форма сохраняется."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def lemmatize_wordform(word: str) -> str:
    """Лемма одной словоформы через pymorphy3."""
    return _MORPH.parse(word)[0].normal_form


def tokenize_lemmas(text: str) -> List[str]:
    """Токенизация + лемматизация."""
    return [lemmatize_wordform(w) for w in tokenize_wordforms(text)]


# ---------------------------------------------------------------------------
# Разрежённые векторы и JSON
# ---------------------------------------------------------------------------

def sparse_vector_from_counts(counts, idf=None):
    """Строит разрежённый вектор; при переданном idf — TF‑IDF."""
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

## Проверки трёх примеров

**Пример 1.** `input/inline.html`:

```html
<html><head><title>служебный</title></head><body>
<p>under<span>standing</span></p><p>second</p>
</body></html>
```

```bash
python -c "
from src.common import _extract_html
from pathlib import Path
print(repr(_extract_html(Path('input/inline.html'))))
"
```

Ожидаемо: `'understanding\nsecond'` — слово не склеено с соседним и не разорвано inline‑тегом, `title` не попал.

**Пример 2.** `input/hidden.html`:

```html
<html><body>
<p>visible</p><div hidden><span>hiddenword</span></div>
<div aria-hidden="true">aria</div>
<div style="display: none">disp</div>
<div style="visibility:hidden">vis</div>
</body></html>
```

```bash
python -c "
from src.common import _extract_html
from pathlib import Path
print(repr(_extract_html(Path('input/hidden.html'))))
"
```

Ожидаемо: `'visible'` — скрытые поддеревья не обходятся, `AttributeError` не возникает.

**Пример 3.** `input/.hiddenfolder/entry.txt` и `input/visible.txt`:

```bash
python -c "
from src.common import read_corpus
print(sorted(read_corpus('input').keys()))
"
```

Ожидаемо: `'.hiddenfolder/entry.txt'` отсутствует, `'visible.txt'` присутствует. Аналогично пропускаются `~$lock.docx` и любые компоненты пути, начинающиеся с `.` или `~$`.

DOCX, ODT и кодировки TXT/HTML (UTF‑8 и Windows‑1251) обрабатываются теми же функциями, что и на втором этапе, — их код не менялся.

**О фактическом выполнении:** я не запускал код в вашей среде и не подтверждаю успешность запусков; проверки выше предназначены для самостоятельного выполнения.