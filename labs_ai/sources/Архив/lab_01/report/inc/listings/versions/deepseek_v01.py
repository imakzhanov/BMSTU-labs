# -*- coding: utf-8 -*-
"""
Строит векторы текстов на русском языке четырьмя способами:
  1) word_forms   — словоформы
  2) lemmas       — начальные формы (pymorphy3)
  3) ngrams       — униграммы + биграммы/триграммы (леммы, PMI >= 1.0, частота >= 2)
  4) dependencies — пары «голова -> зависимое» из spaCy, леммы через pymorphy3

Вход:  ../тексты/<тема>/<файл>
Выход: ./results/<тема>/<файл>.json и ./results/<тема>/<тема>.json
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

# ---------- зависимости ----------
try:
    import pymorphy3
except ImportError:
    print("Не установлен pymorphy3. Установите: pip install pymorphy3")
    sys.exit(1)

try:
    import spacy
    from spacy.language import Language
except ImportError:
    print("Не установлен spaCy. Установите: pip install spacy")
    sys.exit(1)

# Для чтения .docx
try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

# Для чтения .odt
try:
    from odf.opendocument import load as odf_load
    from odf.text import P as OdfP
    from odf.text import H as OdfH
except ImportError:
    odf_load = None

# Для чтения .html
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None


# ---------- пути ----------
SCRIPT_DIR = Path(__file__).resolve().parent
TEXTS_DIR = SCRIPT_DIR.parent / "тексты"
RESULTS_DIR = SCRIPT_DIR / "results"

# ---------- морфология ----------
MORPH = pymorphy3.MorphAnalyzer()

# ---------- spaCy ----------
def load_spacy_model() -> Language:
    try:
        nlp = spacy.load("ru_core_news_sm")
    except OSError:
        print(
            "Модель spaCy 'ru_core_news_sm' не найдена.\n"
            "Установите её командой:\n"
            "    python -m spacy download ru_core_news_sm"
        )
        sys.exit(1)
    return nlp


# ---------- регулярки ----------
# Русские слова, допускаем дефис внутри
WORD_RE = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.IGNORECASE)


def normalize_token(tok: str) -> str:
    return tok.lower().replace("ё", "е")


def lemma_of(word: str) -> str:
    """Начальная форма через pymorphy3, первый разбор."""
    return MORPH.parse(word)[0].normal_form


# ---------- чтение файлов ----------
def read_txt(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    # последняя попытка — с заменами
    return raw.decode("utf-8", errors="replace")


def read_docx(path: Path) -> str:
    if DocxDocument is None:
        raise RuntimeError("python-docx не установлен (pip install python-docx)")
    doc = DocxDocument(str(path))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text:
            parts.append(p.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text:
                    parts.append(cell.text)
    return "\n".join(parts)


def read_odt(path: Path) -> str:
    if odf_load is None:
        raise RuntimeError("odfpy не установлен (pip install odfpy)")
    doc = odf_load(str(path))
    parts: list[str] = []
    for node in doc.getElementsByType(OdfP):
        txt = "".join(str(c) for c in node.childNodes if c.nodeType == c.TEXT_NODE)
        if txt.strip():
            parts.append(txt)
    for node in doc.getElementsByType(OdfH):
        txt = "".join(str(c) for c in node.childNodes if c.nodeType == c.TEXT_NODE)
        if txt.strip():
            parts.append(txt)
    return "\n".join(parts)


def read_html(path: Path) -> str:
    raw = path.read_bytes()
    text = None
    for enc in ("utf-8", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    if BeautifulSoup is not None:
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        # разделяем блоки пробелами, чтобы слова не склеивались
        return soup.get_text(separator=" ")
    # fallback: грубая очистка
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text,
                  flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


READERS = {
    ".txt": read_txt,
    ".docx": read_docx,
    ".odt": read_odt,
    ".html": read_html,
    ".htm": read_html,
}


def read_any(path: Path) -> str:
    ext = path.suffix.lower()
    reader = READERS.get(ext)
    if reader is None:
        raise RuntimeError(f"Неподдерживаемое расширение: {ext}")
    return reader(path)


# ---------- векторизация ----------
def tokenize_words(text: str) -> list[str]:
    """Словоформы: русские слова в нижнем регистре, с дефисом внутри."""
    return [normalize_token(m.group(0)) for m in WORD_RE.finditer(text)]


def to_lemmas(tokens: list[str]) -> list[str]:
    return [lemma_of(t) for t in tokens]


def vector_word_forms(text: str) -> Counter:
    return Counter(tokenize_words(text))


def vector_lemmas_from_tokens(lemmas: list[str]) -> Counter:
    return Counter(lemmas)


def vector_ngrams(lemmas: list[str],
                  min_count: int = 2,
                  min_pmi: float = 1.0) -> Counter:
    """Униграммы + биграммы/триграммы с фильтром по частоте и PMI."""
    n = len(lemmas)
    result: Counter = Counter()

    # униграммы
    uni = Counter(lemmas)
    for w, c in uni.items():
        result[w] += c

    if n < 2:
        return result

    # считаем все n-граммы (для оценки PMI нужны и редкие)
    bigrams_all = Counter(zip(lemmas, lemmas[1:]))
    trigrams_all = Counter(zip(lemmas, lemmas[1:], lemmas[2:]))

    total_bigrams = sum(bigrams_all.values())
    total_trigrams = sum(trigrams_all.values())

    # PMI для биграмм
    if total_bigrams > 0:
        for (w1, w2), c in bigrams_all.items():
            if c < min_count:
                continue
            p_w1 = uni[w1] / n
            p_w2 = uni[w2] / n
            p_pair = c / total_bigrams
            if p_w1 <= 0 or p_w2 <= 0 or p_pair <= 0:
                continue
            pmi = math.log(p_pair / (p_w1 * p_w2))
            if pmi >= min_pmi:
                result[f"{w1} {w2}"] += c

    # PMI для триграмм
    if total_trigrams > 0:
        for (w1, w2, w3), c in trigrams_all.items():
            if c < min_count:
                continue
            p_tri = c / total_trigrams
            p_w1 = uni[w1] / n
            p_w2 = uni[w2] / n
            p_w3 = uni[w3] / n
            if p_w1 <= 0 or p_w2 <= 0 or p_w3 <= 0 or p_tri <= 0:
                continue
            pmi = math.log(p_tri / (p_w1 * p_w2 * p_w3))
            if pmi >= min_pmi:
                result[f"{w1} {w2} {w3}"] += c

    return result


# spaCy-модель загружаем один раз
NLP = load_spacy_model()

# Отключаем всё лишнее, оставляем парсер
if "parser" not in NLP.pipe_names:
    print("В модели spaCy отсутствует parser — зависимости не построить.")
    sys.exit(1)


def vector_dependencies(text: str) -> Counter:
    """Пары «голова -> зависимое», слова приводятся к леммам pymorphy3."""
    result: Counter = Counter()
    # Разбиваем на куски, чтобы не переполнять память на больших текстах
    for doc in NLP.pipe(_split_for_spacy(text)):
        for token in doc:
            if token.is_punct or token.is_space or token.like_num:
                continue
            if token.dep_ == "ROOT":
                continue
            head = token.head
            if head.is_punct or head.is_space or head.like_num:
                continue
            if head.dep_ == "ROOT" and head == token:
                continue

            # берём только кириллические словоформы
            dep_word = token.text
            head_word = head.text
            if not WORD_RE.fullmatch(dep_word):
                continue
            if not WORD_RE.fullmatch(head_word):
                continue

            dep_lemma = lemma_of(normalize_token(dep_word))
            head_lemma = lemma_of(normalize_token(head_word))
            key = f"{head_lemma} -> {dep_lemma}"
            result[key] += 1
    return result


def _split_for_spacy(text: str, max_len: int = 100_000):
    """Простая нарезка по абзацам, чтобы spaCy не падал на очень длинных текстах."""
    buf: list[str] = []
    size = 0
    for para in text.split("\n"):
        if size + len(para) + 1 > max_len and buf:
            yield "\n".join(buf)
            buf = []
            size = 0
        buf.append(para)
        size += len(para) + 1
    if buf:
        yield "\n".join(buf)


# ---------- сборка результата ----------
def build_vector(text: str) -> dict:
    word_forms = vector_word_forms(text)

    tokens = tokenize_words(text)
    lemmas_list = to_lemmas(tokens)
    lemmas = vector_lemmas_from_tokens(lemmas_list)

    ngrams = vector_ngrams(lemmas_list)
    deps = vector_dependencies(text)

    def pack(counter: Counter) -> dict:
        return {
            "count": int(sum(counter.values())),
            "unique_count": len(counter),
            "vector": dict(sorted(counter.items())),
        }

    return {
        "word_forms": pack(word_forms),
        "lemmas": pack(lemmas),
        "ngrams": pack(ngrams),
        "dependencies": pack(deps),
    }


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------- основной цикл ----------
def main() -> None:
    if not TEXTS_DIR.is_dir():
        print(f"Папка с текстами не найдена: {TEXTS_DIR}")
        sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    topics = sorted(p for p in TEXTS_DIR.iterdir() if p.is_dir())
    if not topics:
        print(f"В папке {TEXTS_DIR} нет подпапок-тем.")
        return

    # 1) Сначала читаем ВСЁ в память
    print("Чтение файлов...")
    topic_data: dict[str, dict[str, str]] = {}
    for topic_dir in topics:
        topic_name = topic_dir.name
        files: dict[str, str] = {}
        for file_path in sorted(topic_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in READERS:
                continue
            try:
                text = read_any(file_path)
                files[file_path.stem] = text
                print(f"  [{topic_name}] прочитан {file_path.name} "
                      f"({len(text)} символов)")
            except Exception as e:
                print(f"  [{topic_name}] ОШИБКА чтения {file_path.name}: {e}")
        topic_data[topic_name] = files

    # 2) Строим векторы
    print("\nПостроение векторов...")
    for topic_name in sorted(topic_data):
        files = topic_data[topic_name]
        out_dir = RESULTS_DIR / topic_name
        out_dir.mkdir(parents=True, exist_ok=True)

        combined_parts: list[str] = []

        for file_stem in sorted(files):
            text = files[file_stem]
            combined_parts.append(text)
            try:
                vec = build_vector(text)
                out_path = out_dir / f"{file_stem}.json"
                save_json(out_path, vec)
                print(f"  [{topic_name}] {file_stem}.json: "
                      f"wf={vec['word_forms']['unique_count']}, "
                      f"lem={vec['lemmas']['unique_count']}, "
                      f"ngr={vec['ngrams']['unique_count']}, "
                      f"dep={vec['dependencies']['unique_count']}")
            except Exception as e:
                print(f"  [{topic_name}] ОШИБКА векторизации {file_stem}: {e}")

        # Вектор темы — заново по объединённому тексту
        combined_text = "\n".join(combined_parts)
        try:
            vec = build_vector(combined_text)
            out_path = out_dir / f"{topic_name}.json"
            save_json(out_path, vec)
            print(f"  [{topic_name}] {topic_name}.json (кластер): "
                  f"wf={vec['word_forms']['unique_count']}, "
                  f"lem={vec['lemmas']['unique_count']}, "
                  f"ngr={vec['ngrams']['unique_count']}, "
                  f"dep={vec['dependencies']['unique_count']}")
        except Exception as e:
            print(f"  [{topic_name}] ОШИБКА векторизации кластера: {e}")

    print("\nГотово. Результаты в:", RESULTS_DIR)


if __name__ == "__main__":
    main()