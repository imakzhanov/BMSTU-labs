Изменён только один файл — `src/common.py`. Остальные скрипты (`wordform_vectors.py`, `lemma_vectors.py`, `ngram_context_vectors.py`, `syntax_context_vectors.py`) и их выходные JSON не меняются, так как все они используют `read_corpus()` из общего модуля. Команды запуска остаются прежними.

---

## Изменённые файлы

- `src/common.py` — переписан `read_corpus()` и добавлены функции извлечения для DOCX, ODT, HTML.
- `requirements.txt` — добавлены `python-docx`, `odfpy`, `beautifulsoup4`, `lxml`.

---

## requirements.txt

```txt
pymorphy3>=2.0
spacy>=3.7
scikit-learn>=1.4
numpy>=1.26
python-docx>=1.1
odfpy>=1.4
beautifulsoup4>=4.12
lxml>=5.0
```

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
    # последняя попытка с заменой — не теряем документ целиком
    return raw.decode("utf-8", errors="replace")


def _extract_docx(path: Path) -> str:
    """Извлекает абзацы и текст ячеек таблиц DOCX."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts: List[str] = []

    # iter_inner_content сохраняет порядок абзацев и таблиц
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
                    # объединённые ячейки python-docx отдаёт несколько раз
                    cid = id(cell._tc)
                    if cid in seen:
                        continue
                    seen.add(cid)
                    cells.append(" ".join(cell.text.split()))
                if any(cells):
                    parts.append(" | ".join(cells))

    return "\n".join(parts)


def _extract_odt(path: Path) -> str:
    """
    Извлекает текст ODT в правильном порядке, сохраняя пробелы,
    табуляции, переводы строк и текст после вложенных элементов.
    """
    from odf.opendocument import load
    from odf import text as odf_text
    from odf.element import Element, Text

    doc = load(str(path))

    # Текстовые узлы и элементы, которые несут содержимое
    TEXT_ELEMENTS = {
        odf_text.P, odf_text.H, odf_text.Span, odf_text.A,
        odf_text.LineBreak, odf_text.Tab, odf_text.S,
    }

    def walk(node) -> str:
        """Рекурсивно собирает текст, сохраняя разделители."""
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
            # <text:s text:c="N"/> — N пробелов (по умолчанию 1)
            count = node.getAttribute("c") or "1"
            try:
                return " " * int(count)
            except ValueError:
                return " "

        child_text = "".join(walk(child) for child in node.childNodes)

        # Блочные элементы завершаем переводом строки
        if tag in ("text:p", "text:h"):
            return child_text + "\n"
        return child_text

    body = doc.text
    if body is None:
        return ""
    result = walk(body)
    # нормализуем только хвостовые переводы строк, внутренние пробелы не трогаем
    return result.rstrip("\n")


def _extract_html(path: Path) -> str:
    """Извлекает видимый текст HTML, удаляя script/style и служебную разметку."""
    from bs4 import BeautifulSoup

    raw = _read_text_file(path)
    soup = BeautifulSoup(raw, "lxml")

    # Удаляем всё, что не является видимым содержимым
    for tag in soup(["script", "style", "noscript", "template", "meta", "link"]):
        tag.decompose()

    # Удаляем скрытые элементы
    for tag in soup.find_all(True):
        style = (tag.get("style") or "").replace(" ", "").lower()
        if "display:none" in style or "visibility:hidden" in style:
            tag.decompose()
        elif tag.get("hidden") is not None:
            tag.decompose()
        elif tag.get("aria-hidden") == "true":
            tag.decompose()

    # separator=" " сохраняет границы между словами; strip убирает края
    text = soup.get_text(separator="\n", strip=True)
    return text


def read_corpus(input_dir: str) -> Dict[str, str]:
    """
    Рекурсивно читает поддерживаемые файлы.
    Ключ — относительный путь от input_dir с исходным расширением,
    разделитель '/'. Расширения регистронезависимы.
    """
    root = Path(input_dir)
    docs: Dict[str, str] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        # пропускаем скрытые и служебные файлы
        if path.name.startswith("."):
            continue
        if path.name.startswith("~$"):
            continue

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        rel_key = path.relative_to(root).as_posix()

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

## Команды запуска (без изменений)

```bash
python src/wordform_vectors.py      --input input --output output
python src/lemma_vectors.py         --input input --output output
python src/ngram_context_vectors.py --input input --output output
python src/syntax_context_vectors.py --input input --output output
```

Выходные JSON те же: `wordform_vectors.json`, `lemma_vectors.json`, `ngram_context_vectors.json`, `syntax_context_vectors.json`.

---

## Как независимо проверить, что чтение не потеряло документы и слова

### 1. Проверка полноты документов

Сравните число поддерживаемых файлов в `input/` (рекурсивно, с учётом регистра расширений) с числом ключей в любом выходном JSON.

```bash
# количество поддерживаемых файлов
find input -type f \( -iname '*.txt' -o -iname '*.docx' -o -iname '*.odt' -o -iname '*.html' -o -iname '*.htm' \) ! -name '.*' ! -name '~$*' | wc -l

# количество ключей в JSON
python -c "import json; print(len(json.load(open('output/lemma_vectors.json', encoding='utf-8'))))"
```

Числа должны совпасть (если какой-то файл не прочитался, в консоли будет `[read error] ...`).

### 2. Проверка отсутствия склеек и обрывков

Для каждого типа файлов создайте маленький тестовый документ с известным содержимым и проверьте, что в `lemma_vectors.json` появились ожидаемые леммы, а в `wordform_vectors.json` — ожидаемые словоформы.

Пример для DOCX: файл с абзацем «кошка спит» и таблицей `собака | лает`.

```bash
python -c "
import json
d = json.load(open('output/lemma_vectors.json', encoding='utf-8'))
for key, vec in d.items():
    if 'test' in key:
        print(key, list(vec['freq'].keys()))
"
```

Ожидаемо: в векторе документа присутствуют леммы `кошка`, `спать`, `собака`, `лаять`. Если лемма `кошкаспит` или `собакалает` появилась как одна — значит склейка; если `кошк`/`сп` — обрывок. Наличие отдельных лемм подтверждает корректную токенизацию.

Пример для ODT с форматированием: текст `кошка <span>спит</span> сладко` не должен дать словоформу `кошкаспит` или `спитсладко`. Проверьте `wordform_vectors.json`:

```bash
python -c "
import json
d = json.load(open('output/wordform_vectors.json', encoding='utf-8'))
for key, vec in d.items():
    if 'test' in key:
        print(list(vec['freq'].keys()))
"
```

Ожидаемо: `['кошка', 'спит', 'сладко']`, а не склейки.

### 3. Проверка HTML на служебные блоки

Создайте HTML с большим `<script>` и `<style>`. После чтения в `word_vectors` (контекстном JSON) или `lemma_vectors.json` не должно быть лемм/слов из этих блоков (`function`, `var`, `color`, `margin` и т.п.).

```bash
python -c "
import json
d = json.load(open('output/lemma_vectors.json', encoding='utf-8'))
for key, vec in d.items():
    if key.endswith('.html'):
        bad = {'function','var','color','margin','script','style'} & set(vec['freq'])
        print(key, 'suspicious:', bad if bad else 'ok')
"
```

Если `suspicious: ok` — служебные блоки не попали в текст.

### 4. Проверка регистронезависимости расширений

Переименуйте тестовый файл в `TEST.DOCX` и убедитесь, что его ключ (`TEST.DOCX`) появился в JSON. Ключ сохраняет исходное расширение, но файл читается.

---

**О фактическом выполнении:** я не запускал код в вашей среде и не могу подтвердить успешность запусков. Приведённые проверки предназначены для самостоятельного выполнения.