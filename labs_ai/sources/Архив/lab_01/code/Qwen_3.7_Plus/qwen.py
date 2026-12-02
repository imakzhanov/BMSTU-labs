import os
import sys
import re
import json
import math
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# Требуемые сторонние библиотеки:
# pip install pymorphy3 spacy python-docx beautifulsoup4
# python -m spacy download ru_core_news_sm

import spacy
import pymorphy3
import docx
from bs4 import BeautifulSoup

# --- Настройка путей ---
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR.parents[2] / "тексты"
OUTPUT_DIR = SCRIPT_DIR / "results"

# --- Инициализация NLP ---
try:
    nlp = spacy.load("ru_core_news_sm")
    nlp.max_length = 2000000  # Увеличиваем лимит для больших текстов
except OSError:
    print("Ошибка: модель spaCy 'ru_core_news_sm' не найдена.")
    print("Установите её командой: python -m spacy download ru_core_news_sm")
    sys.exit(1)

morph = pymorphy3.MorphAnalyzer()

# --- Регулярные выражения ---
# Русские слова, возможно с дефисом внутри
WORD_REGEX = re.compile(r'[а-яё]+(?:-[а-яё]+)*', re.IGNORECASE)

# --- Функции чтения текстов ---
def read_txt(path: Path) -> str:
    for enc in ('utf-8', 'cp1251'):
        try:
            with open(path, 'r', encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось декодировать файл {path}")

def read_docx(path: Path) -> str:
    doc = docx.Document(path)
    texts = []
    for p in doc.paragraphs:
        texts.append(p.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    texts.append(p.text)
    return '\n'.join(texts)

def get_odt_text(elem):
    """Рекурсивно извлекает текст из элемента ODT, учитывая спецтеги и tail."""
    parts = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        local_tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
        if local_tag == 's':
            c = child.get('c') or child.get('{urn:oasis:names:tc:opendocument:xmlns:text:1.0}c', '1')
            parts.append(' ' * int(c))
        elif local_tag == 'tab':
            parts.append('\t')
        elif local_tag == 'line-break':
            parts.append('\n')
        else:
            parts.append(get_odt_text(child))
        if child.tail:
            parts.append(child.tail)
    return ''.join(parts)

def read_odt(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        with z.open('content.xml') as f:
            tree = ET.parse(f)
    root = tree.getroot()
    texts = []
    for elem in root.iter():
        local_tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
        if local_tag in ('p', 'h'):
            texts.append(get_odt_text(elem))
    return '\n'.join(texts)

def read_html(path: Path) -> str:
    for enc in ('utf-8', 'cp1251'):
        try:
            with open(path, 'r', encoding=enc) as f:
                content = f.read()
            soup = BeautifulSoup(content, 'html.parser')
            for tag in soup(['script', 'style']):
                tag.decompose()
            return soup.get_text(separator=' ')
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось декодировать файл {path}")

READERS = {
    '.txt': read_txt,
    '.docx': read_docx,
    '.odt': read_odt,
    '.html': read_html
}

# --- Функции векторизации ---
def is_valid_dep_token(t):
    """Проверка токена для синтаксических зависимостей (без проверки на ROOT)."""
    return (t.pos_ not in ('PUNCT', 'NUM', 'SYM', 'X', 'SPACE') and 
            not t.is_space)

def build_vectors(text: str):
    """Строит 4 типа векторов для переданного текста."""
    # 1. word_forms
    raw_words = WORD_REGEX.findall(text.lower())
    word_forms = defaultdict(int)
    for w in raw_words:
        word_forms[w] += 1

    # 2. lemmas
    lemmas_list = [morph.parse(w)[0].normal_form for w in raw_words]
    lemmas = defaultdict(int)
    for l in lemmas_list:
        lemmas[l] += 1

    # 3. ngrams
    unigram_counts = defaultdict(int)
    bigram_counts = defaultdict(int)
    trigram_counts = defaultdict(int)
    
    n_total = len(lemmas_list)
    
    for i in range(n_total):
        unigram_counts[lemmas_list[i]] += 1
        if i < n_total - 1:
            bigram = (lemmas_list[i], lemmas_list[i+1])
            bigram_counts[bigram] += 1
        if i < n_total - 2:
            trigram = (lemmas_list[i], lemmas_list[i+1], lemmas_list[i+2])
            trigram_counts[trigram] += 1

    ngrams = defaultdict(int)
    # Униграммы добавляем всегда
    for w, c in unigram_counts.items():
        ngrams[w] = c
        
    # Биграммы с фильтром
    for bg, c in bigram_counts.items():
        if c >= 2:
            pmi = math.log2((c * n_total) / (unigram_counts[bg[0]] * unigram_counts[bg[1]]))
            if pmi >= 1.0:
                ngrams[f"{bg[0]} {bg[1]}"] = c
                
    # Триграммы с фильтром
    for tg, c in trigram_counts.items():
        if c >= 2:
            pmi = math.log2((c * (n_total ** 2)) / (unigram_counts[tg[0]] * unigram_counts[tg[1]] * unigram_counts[tg[2]]))
            if pmi >= 1.0:
                ngrams[f"{tg[0]} {tg[1]} {tg[2]}"] = c

    # 4. dependencies
    dependencies = defaultdict(int)
    doc = nlp(text)
    for token in doc:
        # Исключаем только сам токен-корень
        if token.dep_ == 'ROOT' or token.head == token:
            continue
        if not is_valid_dep_token(token):
            continue
        
        head = token.head
        # Главное слово-корень оставляем, но проверяем его часть речи
        if not is_valid_dep_token(head):
            continue
        
        head_lemma = morph.parse(head.text)[0].normal_form
        dep_lemma = morph.parse(token.text)[0].normal_form
        
        key = f"{head_lemma} -> {dep_lemma}"
        dependencies[key] += 1

    # Формирование итогового словаря
    def format_vector(vec_dict):
        count = sum(vec_dict.values())
        return {
            "count": count,
            "unique_count": len(vec_dict),
            "vector": dict(vec_dict)
        }

    return {
        "word_forms": format_vector(word_forms),
        "lemmas": format_vector(lemmas),
        "ngrams": format_vector(ngrams),
        "dependencies": format_vector(dependencies)
    }

def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# --- Основная логика ---
def main():
    if not INPUT_DIR.exists():
        print(f"Ошибка: Папка {INPUT_DIR} не найдена.")
        sys.exit(1)

    # 1. Читаем все тексты в память
    print("Чтение файлов в память...")
    all_texts = {}
    topics = sorted([d for d in INPUT_DIR.iterdir() if d.is_dir()])
    
    for topic_dir in topics:
        topic_name = topic_dir.name
        all_texts[topic_name] = {}
        files = sorted([f for f in topic_dir.iterdir() if f.is_file() and f.suffix.lower() in READERS])
        
        for file_path in files:
            try:
                reader = READERS[file_path.suffix.lower()]
                text = reader(file_path)
                all_texts[topic_name][file_path.stem] = text
                print(f"  Прочитан: {topic_name}/{file_path.name}")
            except Exception as e:
                print(f"  Ошибка при чтении {topic_name}/{file_path.name}: {e}")

    # 2. Строим векторы и сохраняем
    print("\nПостроение векторов и сохранение результатов...")
    for topic_name, files_dict in all_texts.items():
        print(f"\nТема: {topic_name}")
        
        # Объединяем текст для кластера
        cluster_text = "\n".join(files_dict.values())
        
        # Строим вектор кластера
        try:
            cluster_vectors = build_vectors(cluster_text)
            cluster_path = OUTPUT_DIR / topic_name / f"{topic_name}.json"
            save_json(cluster_vectors, cluster_path)
            print(f"  Сохранен кластер: {cluster_path.name} "
                  f"(wf:{cluster_vectors['word_forms']['unique_count']}, "
                  f"lem:{cluster_vectors['lemmas']['unique_count']}, "
                  f"ng:{cluster_vectors['ngrams']['unique_count']}, "
                  f"dep:{cluster_vectors['dependencies']['unique_count']})")
        except Exception as e:
            print(f"  Ошибка при обработке кластера {topic_name}: {e}")

        # Строим векторы для каждого файла
        for file_stem, file_text in files_dict.items():
            try:
                file_vectors = build_vectors(file_text)
                file_path = OUTPUT_DIR / topic_name / f"{file_stem}.json"
                save_json(file_vectors, file_path)
                print(f"  Сохранен файл: {file_path.name} "
                      f"(wf:{file_vectors['word_forms']['unique_count']}, "
                      f"lem:{file_vectors['lemmas']['unique_count']}, "
                      f"ng:{file_vectors['ngrams']['unique_count']}, "
                      f"dep:{file_vectors['dependencies']['unique_count']})")
            except Exception as e:
                print(f"  Ошибка при обработке файла {file_stem}: {e}")

    print("\nГотово!")

if __name__ == "__main__":
    main()