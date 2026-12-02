import os
import re
import json
import math
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

import pymorphy3
import spacy
from bs4 import BeautifulSoup
from docx import Document

def process_odt_element(elem, ns):
    """
    Рекурсивно собирает текст из элемента ODT, обрабатывая спецтеги пробелов и переносов.
    """
    text_parts = []
    
    # Обработка спец-тегов ODT
    if elem.tag == f'{{{ns["text"]}}}s':
        # <text:s text:c="N"/> - пробелы. Атрибут text:c указывает количество.
        count_attr = elem.attrib.get(f'{{{ns["text"]}}}c', '1')
        try:
            count = int(count_attr)
        except ValueError:
            count = 1
        return ' ' * count
    
    elif elem.tag == f'{{{ns["text"]}}}tab':
        # <text:tab/> - табуляция
        return '\t'
    
    elif elem.tag == f'{{{ns["text"]}}}line-break':
        # <text:line-break/> - перенос строки
        return '\n'
    
    # Для остальных элементов обходим детей
    for child in elem:
        # Сначала текст до ребенка
        if child.tail:
            # child.tail — это текст после закрывающего тега ребенка, но внутри текущего родителя
            # В данном случае мы обрабатываем детей в цикле, поэтому tail ребенка
            # будет добавлен в конце итерации или через специальный механизм.
            pass
        
        # Текст самого ребенка (рекурсивно)
        text_parts.append(process_odt_element(child, ns))
        
        # Текст после ребенка
        if child.tail:
            text_parts.append(child.tail)
            
    # Если у элемента нет детей, но есть собственный текст
    if not list(elem) and elem.text:
        return elem.text if not text_parts else "".join(text_parts)
    
    # Если элемент имеет и текст в начале, и детей
    result = "".join(text_parts)
    if elem.text:
        result = elem.text + result
        
    return result

def get_text_from_file(file_path):
    ext = file_path.suffix.lower()
    
    if ext == '.txt':
        for enc in ['utf-8', 'cp1251']:
            try:
                return file_path.read_text(encoding=enc)
            except (UnicodeDecodeError, LookupError):
                continue
        raise ValueError(f"Не удалось определить кодировку файла {file_path.name}")

    elif ext == '.html':
        content = None
        for enc in ['utf-8', 'cp1251']:
            try:
                with open(file_path, 'rb') as f:
                    raw_data = f.read()
                    content = raw_data.decode(enc)
                    break
            except (UnicodeDecodeError, LookupError):
                continue
        if content is None:
            raise ValueError(f"Не удалось определить кодировку HTML {file_path.name}")
        
        soup = BeautifulSoup(content, 'html.parser')
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()
        return soup.get_text(separator=' ', strip=True)

    elif ext == '.docx':
        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    full_text.append(cell.text)
        return '\n'.join(full_text)

    elif ext == '.odt':
        try:
            with zipfile.ZipFile(file_path) as z:
                content_xml = z.read('content.xml')
                root = ET.fromstring(content_xml)
                
                ns = {
                    'text': 'urn:oasis:names:tc:opendocument:xmlns:text:1.0',
                    'office': 'urn:oasis:names:tc:opendocument:xmlns:office:1.0'
                }
                
                text_content = []
                for elem in root.iter():
                    if elem.tag in (f'{{{ns["text"]}}}p', f'{{{ns["text"]}}}h'):
                        text_content.append(process_odt_element(elem, ns))
                
                result = '\n'.join(text_content)
                if not result.strip():
                    print(f"Предупреждение: Файл {file_path.name} оказался пустым после разбора ODT")
                return result
        except Exception as e:
            raise ValueError(f"Ошибка при разборе ODT {file_path.name}: {e}")
    
    return ""

def tokenize_words(text):
    return re.findall(r'\b[а-яё]+(?:-[а-яё]+)*\b', text.lower())

class Vectorizer:
    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()
        try:
            self.nlp = spacy.load("ru_core_news_sm")
        except OSError:
            print("Ошибка: Модель 'ru_core_news_sm' не найдена. Установите её: python -m spacy download ru_core_news_sm")
            exit(1)

    def get_lemma(self, word):
        return self.morph.parse(word)[0].normal_form

    def build_vectors(self, text_data):
        words = tokenize_words(text_data)
        wf_vec = Counter(words)
        
        lemmas = [self.get_lemma(w) for w in words]
        lem_vec = Counter(lemmas)
        
        ng_vec = Counter(lemmas)
        total_tokens = len(lemmas)
        
        if total_tokens > 0:
            for n in [2, 3]:
                candidates = []
                for i in range(len(lemmas) - n + 1):
                    candidates.append(tuple(lemmas[i:i+n]))
                
                cand_counts = Counter(candidates)
                for ngram, count in cand_counts.items():
                    if count >= 2:
                        p_ngram = count / total_tokens
                        p_prod = 1.0
                        for word in ngram:
                            p_prod *= (lem_vec[word] / total_tokens)
                        
                        pmi = math.log2(p_ngram / p_prod) if p_prod > 0 else 0
                        if pmi >= 1.0:
                            ng_vec[" ".join(ngram)] = count

        dep_vec = Counter()
        doc = self.nlp(text_data)
        for token in doc:
            if token.dep_ == 'ROOT' or token.pos_ in ('PUNCT', 'NUM', 'SPACE') or not token.text.strip():
                continue
            
            head = token.head
            if head.pos_ not in ('PUNCT', 'NUM', 'SPACE'):
                h_lemma = self.get_lemma(head.text.lower())
                t_lemma = self.get_lemma(token.text.lower())
                dep_vec[f"{h_lemma} -> {t_lemma}"] += 1

        return {
            "word_forms": self._format_vec(wf_vec),
            "lemmas": self._format_vec(lem_vec),
            "ngrams": self._format_vec(ng_vec),
            "dependencies": self._format_vec(dep_vec)
        }

    def _format_vec(self, counter):
        return {
            "count": sum(counter.values()),
            "unique_count": len(counter),
            "vector": dict(counter)
        }

def main():
    base_path = Path(__file__).resolve().parent
    input_dir = base_path.parents[2] / "тексты"
    results_dir = base_path / "results"
    
    if not input_dir.exists():
        print(f"Папка {input_dir} не найдена.")
        return

    vec_engine = Vectorizer()
    
    all_data = {} 
    topics = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    
    for topic_path in topics:
        topic_name = topic_path.name
        all_data[topic_name] = {}
        files = sorted([f for f in topic_path.iterdir() if f.suffix.lower() in ('.txt', '.docx', '.odt', '.html')])
        
        for f_path in files:
            try:
                text_content = get_text_from_file(f_path)
                all_data[topic_name][f_path.name] = text_content
            except Exception as e:
                print(f"Ошибка при чтении {f_path}: {e}")

    for topic_name in sorted(all_data.keys()):
        print(f"Обработка темы: {topic_name}")
        topic_folder = results_dir / topic_name
        topic_folder.mkdir(parents=True, exist_ok=True)
        
        full_topic_text = "\n".join(all_data[topic_name].values())
        
        cluster_vec = vec_engine.build_vectors(full_topic_text)
        with open(topic_folder / f"{topic_name}.json", 'w', encoding='utf-8') as f:
            json.dump(cluster_vec, f, ensure_ascii=False, indent=2)
        
        for filename, text_content in sorted(all_data[topic_name].items()):
            try:
                file_vec = vec_engine.build_vectors(text_content)
                out_name = Path(filename).stem + ".json"
                with open(topic_folder / out_name, 'w', encoding='utf-8') as f:
                    json.dump(file_vec, f, ensure_ascii=False, indent=2)
                print(f"  - Файл {filename}: OK")
            except Exception as e:
                print(f"  - Ошибка векторизации {filename}: {e}")

    print("\nРабота завершена.")

if __name__ == "__main__":
    main()