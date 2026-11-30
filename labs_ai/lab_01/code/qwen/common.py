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
from bs4 import BeautifulSoup, Doctype, Comment, CData, NavigableString, Tag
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
    - Doctype, Comment, CData — пропускаются.
    - NavigableString (не Tag) — возвращается как текст.
    - Tag — рекурсивная обработка детей.
    - script/style/head/noscript/iframe — пропускаются.
    - Элементы с атрибутом hidden — пропускаются.
    - br — перевод строки.
    - td/th — разделяются пробелом.
    - Блочные элементы — разделяются переводом строки.
    - Инлайновые элементы — склеиваются без пробела.
    """
    # Пропускаем Doctype, Comment, CData
    if isinstance(elem, (Doctype, Comment, CData)):
        return ""
    
    # Если это NavigableString (не Tag), просто возвращаем текст
    if isinstance(elem, NavigableString):
        return str(elem)
    
    # Если это Tag
    if isinstance(elem, Tag):
        # Пропускаем служебные теги
        if elem.name in ("script", "style", "head", "noscript", "iframe"):
            return ""
        
        # Пропускаем скрытые элементы
        if elem.get("hidden") is not None:
            return ""
        
        parts: List[str] = []
        for node in elem.children:
            # Пропускаем Doctype, Comment, CData
            if isinstance(node, (Doctype, Comment, CData)):
                continue
            
            if isinstance(node, Tag):
                # Пропускаем служебные теги
                if node.name in ("script", "style", "head", "noscript", "iframe"):
                    continue
                # Пропускаем скрытые элементы
                if node.get("hidden") is not None:
                    continue
                
                if node.name == "br":
                    parts.append("\n")
                    continue
                
                if node.name in ("td", "th"):
                    # Ячейки таблицы — разделяем пробелом
                    child_text = _html_text(node)
                    parts.append(child_text)
                    parts.append(" ")
                    continue
                
                child_text = _html_text(node)
                parts.append(child_text)
                
                # Блочные элементы — добавляем перевод строки
                if node.name in _BLOCK_TAGS and child_text.strip():
                    parts.append("\n")
            else:
                # NavigableString
                parts.append(str(node))
        
        return "".join(parts)
    
    return ""


def read_html(path: Path) -> str:
    raw = path.read_bytes()
    text = _decode_html(raw)
    soup = BeautifulSoup(text, "lxml")
    
    # Извлекаем body
    body = soup.find("body")
    if body is None:
        body = soup  # фолбэк, если body нет
    
    return _html_text(body).strip()


# ---------- DOCX ----------
def read_docx(path: Path) -> str:
    """
    Читает DOCX, обходя элементы тела документа в порядке их появления.
    """
    doc = DocxDocument(str(path))
    parts: List[str] = []
    
    # Обходим элементы тела документа в порядке появления
    for element in doc.element.body:
        tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag
        
        if tag == "p":
            # Абзац
            para = None
            for p in doc.paragraphs:
                if p._element is element:
                    para = p
                    break
            if para:
                parts.append(para.text)
                parts.append("\n")
        elif tag == "tbl":
            # Таблица
            table = None
            for t in doc.tables:
                if t._element is element:
                    table = t
                    break
            if table:
                for row in table.rows:
                    cells_text: List[str] = []
                    for cell in row.cells:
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
    - text:tab — '\t', text:line-break — '\n'.
    - text:s — пробелы, количество берётся из атрибута text:c (по умолчанию 1).
    - Остальные контейнеры — просто конкатенация детей.
    - elem.text и child.tail сохраняются как есть.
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
            # text:s с атрибутом text:c
            c = child.get(f"{{{_ODT_TEXT_NS}}}c", "1")
            try:
                count = int(c)
            except ValueError:
                count = 1
            parts.append(" " * count)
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
