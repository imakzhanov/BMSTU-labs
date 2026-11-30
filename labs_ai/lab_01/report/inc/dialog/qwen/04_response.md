## Изменённые файлы

Изменяется только `src/common.py` (логика чтения) и `requirements.txt`. Скрипты `script1..script4` остаются без изменений — они работают через `process_documents`, который теперь поддерживает новые форматы.

### Дерево файлов

```
project/
├── requirements.txt
├── src/
│   ├── common.py              ← переписан
│   ├── script1_wordforms.py   ← без изменений
│   ├── script2_lemmas.py      ← без изменений
│   ├── script3_ngrams.py      ← без изменений
│   └── script4_syntax.py      ← без изменений
```

### requirements.txt

```txt
pymorphy3==2.0.2
spacy==3.7.2
numpy==1.26.2
python-docx==1.1.0
odfpy==1.4.1
beautifulsoup4==4.12.2
lxml==4.9.3
chardet==5.2.0
```

### Команды установки

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_sm
```

### src/common.py

```python
"""
Общий модуль: чтение корпуса (TXT/HTML/DOCX/ODT), токенизация,
лемматизация, сохранение JSON.
"""
import json
import os
import re
import zipfile
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

import pymorphy3
from lxml import etree
from bs4 import BeautifulSoup, Comment, CData
from docx import Document as DocxDocument


# ---------- Кэш морфологического анализатора ----------
_morph_cache: Dict[str, pymorphy3.MorphAnalyzer] = {}


def get_morph() -> pymorphy3.MorphAnalyzer:
    if "ru" not in _morph_cache:
        _morph_cache["ru"] = pymorphy3.MorphAnalyzer()
    return _morph_cache["ru"]


def lemmatize_word(word: str) -> str:
    morph = get_morph()
    lowered = word.lower()
    parsed = morph.parse(lowered)
    if parsed:
        return parsed[0].normal_form
    return lowered


# ---------- Поддержка форматов ----------
SUPPORTED_EXTS = {".txt", ".html", ".htm", ".docx", ".odt"}


def is_hidden(path: Path) -> bool:
    """Скрытые/служебные файлы и папки: начинаются с '.' или '~'."""
    return any(part.startswith(".") or part.startswith("~") for part in path.parts)


# ---------- TXT ----------
def read_txt(path: Path) -> str:
    """Читает TXT, пробуя UTF-8, затем Windows-1251."""
    raw = path.read_bytes()
    for enc in ("utf-8", "windows-1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"не удалось декодировать TXT (UTF-8 / Windows-1251): {path}")


# ---------- HTML ----------
_HTML_META_CHARSET_RE = re.compile(
    rb"""<meta[^>]+?charset\s*=\s*["']?\s*([A-Za-z0-9_\-]+)""", re.IGNORECASE
)
_HTML_META_CONTENT_RE = re.compile(
    rb"""<meta[^>]+?content\s*=\s*["'][^"']*?charset=([A-Za-z0-9_\-]+)""",
    re.IGNORECASE,
)


def _detect_html_encoding(raw: bytes) -> Optional[str]:
    m = _HTML_META_CHARSET_RE.search(raw)
    if m:
        return m.group(1).decode("ascii", errors="ignore").strip()
    m = _HTML_META_CONTENT_RE.search(raw)
    if m:
        return m.group(1).decode("ascii", errors="ignore").strip()
    return None


def _decode_html(raw: bytes) -> str:
    enc = _detect_html_encoding(raw)
    if enc:
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            pass
    for e in ("utf-8", "windows-1251"):
        try:
            return raw.decode(e)
        except UnicodeDecodeError:
            continue
    raise ValueError("не удалось декодировать HTML")


_BLOCK_TAGS = {
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
    "li", "tr", "blockquote", "pre", "table", "ul", "ol", "dl",
    "dt", "dd", "section", "article", "header", "footer", "nav",
    "aside", "main", "figure", "figcaption", "address",
}


def _html_text(elem) -> str:
    """
    Рекурсивно извлекает видимый текст HTML.
    - script/style/comment/cdata — пропускаются.
    - <br> — перевод строки.
    - Блочные элементы — разделяются переводом строки.
    - Инлайновые элементы — склеиваются без пробела (сохраняет
      цельность слова, разбитого тегами: <b>при</b>вет → «привет»).
    - Текстовые узлы берутся как есть (со своими пробелами).
    """
    if elem.name in ("script", "style", "head"):
        return ""
    if isinstance(elem, (Comment, CData)):
        return ""

    parts: List[str] = []
    for node in elem.children:
        if isinstance(node, (Comment, CData)):
            continue
        if hasattr(node, "name"):
            if node.name in ("script", "style", "head"):
                continue
            if node.name == "br":
                parts.append("\n")
                continue
            child_text = _html_text(node)
            parts.append(child_text)
            if node.name in _BLOCK_TAGS and child_text:
                parts.append("\n")
        else:
            # Текстовый узел
            parts.append(str(node))
    return "".join(parts)


def read_html(path: Path) -> str:
    raw = path.read_bytes()
    text = _decode_html(raw)
    soup = BeautifulSoup(text, "lxml")
    # Удаляем служебное
    for tag in soup(["script", "style", "head", "noscript", "iframe"]):
        tag.decompose()
    return _html_text(soup)


# ---------- DOCX ----------
def read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    parts: List[str] = []
    # Обычные абзацы
    for para in doc.paragraphs:
        parts.append(para.text)
        parts.append("\n")
    # Таблицы: по строкам, ячейки разделяем пробелом
    for table in doc.tables:
        for row in table.rows:
            cells_text: List[str] = []
            for cell in row.cells:
                # В ячейке могут быть свои абзацы — склеиваем через пробел
                cell_text = " ".join(p.text for p in cell.paragraphs if p.text)
                cells_text.append(cell_text)
            parts.append(" ".join(cells_text))
            parts.append("\n")
    return "".join(parts)


# ---------- ODT ----------
_ODT_TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _odt_walk(elem) -> str:
    """
    Рекурсивный обход ODT content.xml.
    - text:p / text:h — абзац/заголовок, в конце добавляем '\n'.
    - text:tab — '\t', text:line-break — '\n', text:s — ' '.
    - Остальные контейнеры (text:span, text:a, text:h и др.) —
      просто конкатенация детей.
    - elem.text и child.tail сохраняются как есть (в них живут
      пробелы и текст вокруг вложенных элементов).
    """
    parts: List[str] = []
    if elem.text:
        parts.append(elem.text)

    for child in elem:
        ln = _local_name(child.tag)
        if ln == "tab":
            parts.append("\t")
        elif ln == "line-break":
            parts.append("\n")
        elif ln == "s":
            parts.append(" ")
        elif ln in ("p", "h"):
            parts.append(_odt_walk(child))
            parts.append("\n")
        else:
            parts.append(_odt_walk(child))
        if child.tail:
            parts.append(child.tail)

    return "".join(parts)


def read_odt(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as zf:
            with zf.open("content.xml") as f:
                tree = etree.parse(f)
    except (KeyError, zipfile.BadZipFile) as e:
        raise ValueError(f"некорректный ODT-архив: {path} ({e})")

    root = tree.getroot()
    body = root.find("{%s}body" % root.nsmap.get("office", ""))
    if body is None:
        # Фолбэк: ищем body по любому namespace
        for child in root:
            if _local_name(child.tag) == "body":
                body = child
                break
    if body is None:
        raise ValueError(f"в ODT не найден <office:body>: {path}")

    return _odt_walk(body)


# ---------- Диспетчер ----------
def read_document(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    if ext == ".txt":
        return read_txt(path)
    if ext in (".html", ".htm"):
        return read_html(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".odt":
        return read_odt(path)
    return None


# ---------- Чтение корпуса ----------
def read_corpus(input_dir: str) -> List[Tuple[str, str]]:
    """
    Рекурсивно обходит input_dir, читает поддерживаемые форматы.
    Ключ — относительный путь с исходным расширением, разделитель '/'.
    Скрытые/служебные файлы игнорируются. При ошибке чтения
    выводится путь и причина, обработка продолжается.
    """
    input_path = Path(input_dir)
    documents: List[Tuple[str, str]] = []

    for file_path in sorted(input_path.rglob("*")):
        if not file_path.is_file():
            continue
        if is_hidden(file_path):
            continue
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTS:
            continue  # неподдерживаемые форматы — тихо игнорируем

        rel_path = file_path.relative_to(input_path)
        doc_key = rel_path.as_posix()  # всегда '/'

        try:
            content = read_document(file_path)
        except Exception as e:
            print(f"[common] Ошибка чтения {doc_key}: {e}")
            continue

        if content is None:
            continue

        documents.append((doc_key, content))

    return documents


# ---------- Токенизация / лемматизация ----------
_TOKEN_RE = re.compile(r"[а-яА-ЯёЁ]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    return [lemmatize_word(t) for t in tokens]


def process_documents(input_dir: str) -> Dict[str, Dict[str, Any]]:
    documents = read_corpus(input_dir)
    processed: Dict[str, Dict[str, Any]] = {}
    for doc_key, content in documents:
        tokens = tokenize(content)
        lemmas = lemmatize_tokens(tokens)
        processed[doc_key] = {"tokens": tokens, "lemmas": lemmas, "raw": content}
    return processed


# ---------- Сохранение JSON ----------
def save_json(data: Any, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
```

### Команды запуска (без изменений)

```bash
python src/script1_wordforms.py --input input --output output
python src/script2_lemmas.py   --input input --output output
python src/script3_ngrams.py   --input input --output output
python src/script4_syntax.py   --input input --output output
```

## Независимая проверка качества чтения

Цель — убедиться, что:
1. Не потерялись документы (прочитаны все поддерживаемые файлы, кроме скрытых).
2. Не потерялись слова (суммарное число токенов по корпусу разумно).
3. Нет склеек (слишком длинные «слова») и обрывков (осколков).

Скрипт проверки `check_reading.py` (положить в корень проекта):

```python
"""check_reading.py — независимая проверка чтения корпуса."""
import os
import re
from pathlib import Path
from collections import Counter

from src.common import read_corpus, tokenize, SUPPORTED_EXTS, is_hidden

INPUT_DIR = "input"
# «Подозрительно длинные» токены — признак склейки
MAX_TOKEN_LEN = 40
# Однобуквенные токены, которых НЕ должно быть (обрывки/мусор)
BAD_SINGLETONS = set("бвгджзйклмнпрстфцчшщъьэ")  # не гласные и не типичные частицы

def main():
    root = Path(INPUT_DIR)

    # 1) Ожидаемый список документов
    expected = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if is_hidden(p):
            continue
        if p.suffix.lower() in SUPPORTED_EXTS:
            expected.append(p.relative_to(root).as_posix())

    # 2) Реально прочитанные
    docs = read_corpus(INPUT_DIR)
    got = [k for k, _ in docs]

    missing = set(expected) - set(got)
    extra   = set(got) - set(expected)
    print(f"Ожидалось документов: {len(expected)}")
    print(f"Прочитано документов: {len(got)}")
    if missing:
        print("ПРОПАЛИ:", sorted(missing))
    if extra:
        print("ЛИШНИЕ :", sorted(extra))

    # 3) Статистика по токенам
    total_tokens = 0
    long_tokens = Counter()
    bad_singletons = Counter()
    per_doc = {}

    for key, text in docs:
        toks = tokenize(text)
        total_tokens += len(toks)
        per_doc[key] = len(toks)
        for t in toks:
            if len(t) > MAX_TOKEN_LEN:
                long_tokens[t] += 1
            if len(t) == 1 and t in BAD_SINGLETONS:
                bad_singletons[t] += 1

    print(f"\nВсего токенов по корпусу: {total_tokens}")
    print(f"Токенов на документ (min/avg/max): "
          f"{min(per_doc.values()) if per_doc else 0} / "
          f"{(sum(per_doc.values())/len(per_doc)) if per_doc else 0:.1f} / "
          f"{max(per_doc.values()) if per_doc else 0}")

    if long_tokens:
        print(f"\nПодозрительно длинные токены (>{MAX_TOKEN_LEN}): "
              f"{len(long_tokens)} уникальных, всего вхождений {sum(long_tokens.values())}")
        for t, c in long_tokens.most_common(10):
            print(f"  {t!r}  x{c}")
    else:
        print("\nПодозрительно длинных токенов нет — склеек не обнаружено.")

    if bad_singletons:
        print(f"\nПодозрительные однобуквенные токены (обрывки): "
              f"{sum(bad_singletons.values())} вхождений")
        for t, c in bad_singletons.most_common(10):
            print(f"  {t!r}  x{c}")
    else:
        print("Обрывков (мусорных однобуквенных токенов) не обнаружено.")

    # 4) Ручная выборка — сверка первых 100 символов исходного текста
    print("\n--- Выборка: первые 120 символов извлечённого текста ---")
    for key, text in docs[:5]:
        sample = text.strip().replace("\n", "\\n")[:120]
        print(f"  {key}: {sample!r}")

if __name__ == "__main__":
    main()
```

### Как запускать проверку

```bash
# 1. Положить в input/ файлы разных форматов (в т.ч. вложенные папки),
#    добавить скрытый файл (.hidden.txt) и неподдерживаемый формат (file.pdf).
# 2. Запустить проверку ДО векторизации:
python check_reading.py

# 3. Прогнать все четыре скрипта:
python src/script1_wordforms.py --input input --output output
python src/script2_lemmas.py   --input input --output output
python src/script3_ngrams.py   --input input --output output
python src/script4_syntax.py   --input input --output output

# 4. Убедиться, что число ключей в JSON совпадает с числом прочитанных документов:
python -c "import json,glob; \
 [print(f, len(json.load(open(f,encoding='utf-8')))) \
  for f in sorted(glob.glob('output/*.json'))]"
```

### Критерии успешной проверки

- `ПРОПАЛИ:` и `ЛИШНИЕ:` — пустые.
- Скрытые файлы (`.hidden.txt`, `~temp.docx`) и `.pdf` не упоминаются.
- `Подозрительно длинных токенов нет` (или единичные случаи, объяснимые терминологией).
- `Обрывков ... не обнаружено`.
- В выборке видны осмысленные фрагменты текста без склеек вида «словослово» там, где в исходнике был пробел, и без разрывов «сло во» там, где слово было разбито форматированием.
- Число ключей во всех четырёх JSON равно числу прочитанных документов (для script1 и script2) или числу уникальных слов/пар (для script3 и script4 — это отдельная история, но `wordforms_vectors.json` и `lemmas_vectors.json` должны содержать ровно по одному ключу на документ).

### Команды установки (напоминание)

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_sm
```