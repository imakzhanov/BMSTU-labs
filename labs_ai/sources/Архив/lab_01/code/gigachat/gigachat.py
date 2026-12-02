import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import docx
from bs4 import BeautifulSoup
from lxml import etree
from pymorphy3 import MorphAnalyzer
from pymorphy3.analyzer import Parse

try:
    import spacy
except ImportError:
    print("Ошибка: не установлена библиотека spacy. Выполните: pip install spacy")
    sys.exit(1)


class TextVectorizer:
    def __init__(self):
        self.morph = MorphAnalyzer()
        self._load_spacy()
        self.token_re = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.IGNORECASE)

    def _load_spacy(self):
        try:
            self.nlp = spacy.load("ru_core_news_sm")
        except OSError:
            print(
                "Ошибка: модель spaCy 'ru_core_news_sm' не найдена. "
                "Выполните: python -m spacy download ru_core_news_sm"
            )
            sys.exit(1)

    def _read_file(self, path: Path) -> str:
        text = ""
        encodings = ["utf-8", "cp1251"]
        
        if path.suffix.lower() == ".txt":
            for enc in encodings:
                try:
                    text = path.read_text(encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
        
        elif path.suffix.lower() == ".docx":
            try:
                doc = docx.Document(path)
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
                tables = []
                for table in doc.tables:
                    for row in table.rows:
                        cells_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                        if cells_text:
                            tables.append(" ".join(cells_text))
                text = "\n".join(paragraphs + tables)
            except Exception as e:
                print(f"Ошибка чтения .docx {path.name}: {e}")
        
        elif path.suffix.lower() == ".odt":
            try:
                with zipfile.ZipFile(path) as odt_zip:
                    with odt_zip.open("content.xml") as content_file:
                        tree = etree.parse(content_file)
                        ns = {
                            "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
                            "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
                        }
                        
                        body = tree.find(".//office:body", namespaces=ns)
                        if body is None:
                            return ""
                        
                        text_content = body.find(".//office:text", namespaces=ns)
                        if text_content is None:
                            return ""

                        paragraphs = []
                        # Ищем все абзацы и заголовки во всем документе (включая таблицы и списки)
                        for block in text_content.xpath(".//text:p | .//text:h", namespaces=ns):
                            # Пропускаем абзацы, которые находятся внутри других абзацев (вложенность p в p)
                            parent = block.getparent()
                            if parent is not None and parent.tag == f"{{{ns['text']}}}p":
                                continue
                                
                            para_text = self._collect_odt_node_text(block, ns)
                            if para_text.strip():
                                paragraphs.append(para_text.strip())
                                
                        text = "\n".join(paragraphs)
            except Exception as e:
                print(f"Ошибка чтения .odt {path.name}: {e}")

        elif path.suffix.lower() in [".html", ".htm"]:
            for enc in encodings:
                try:
                    raw = path.read_bytes()
                    soup = BeautifulSoup(raw, "html.parser")
                    for script in soup(["script", "style"]):
                        script.decompose()
                    text = soup.get_text(separator=" ")
                    break
                except UnicodeDecodeError:
                    continue
        
        return text

    def _collect_odt_node_text(self, node, ns: Dict[str, str]) -> str:
        """Рекурсивно собирает текст из узла ODT и всех его потомков."""
        parts = []
        
        # Текст самого узла (до первого дочернего элемента)
        if node.text:
            parts.append(node.text)
            
        for child in node:
            if child.tag == f"{{{ns['text']}}}s":
                count = int(child.attrib.get(f"{{{ns['text']}}}c", "1"))
                parts.append(" " * count)
            elif child.tag == f"{{{ns['text']}}}tab":
                parts.append("\t")
            elif child.tag == f"{{{ns['text']}}}line-break":
                parts.append("\n")
            else:
                # Рекурсивный сбор текста для вложенных span и других тегов
                parts.append(self._collect_odt_node_text(child, ns))
            
            # Обязательно сохраняем tail (текст после закрывающего тега)
            if child.tail:
                parts.append(child.tail)
                
        return "".join(parts)

    def _tokenize(self, text: str) -> List[str]:
        return [match.group(0).lower() for match in self.token_re.finditer(text)]

    def _get_normal_form(self, token: str) -> str:
        parse: Parse = self.morph.parse(token)[0]
        return parse.normal_form

    def _build_ngrams(self, lemmas: List[str]) -> Counter:
        if not lemmas:
            return Counter()
            
        unigrams = lemmas
        bigrams = [f"{lemmas[i]} {lemmas[i+1]}" for i in range(len(lemmas) - 1)]
        trigrams = [f"{lemmas[i]} {lemmas[i+1]} {lemmas[i+2]}" for i in range(len(lemmas) - 2)]
        
        counts = Counter(unigrams + bigrams + trigrams)
        
        total_lemmas = len(lemmas)
        if total_lemmas == 0:
            return Counter()
            
        unigram_probs = Counter(lemmas)
        for k in unigram_probs:
            unigram_probs[k] = unigram_probs[k] / total_lemmas
            
        filtered = {k: v for k, v in counts.items() if len(k.split()) == 1 or v >= 2}
        
        pmi_ngrams = {}
        for ngram, count in filtered.items():
            parts = ngram.split()
            if len(parts) == 1:
                pmi_ngrams[ngram] = count
                continue
                
            p_ngram = count / total_lemmas
            
            p_parts = 1.0
            for part in parts:
                p_parts *= unigram_probs.get(part, 1e-10)
                
            if p_parts > 0:
                pmi = math.log2(p_ngram / p_parts)
            else:
                pmi = float('-inf')
                
            if pmi >= 1.0:
                pmi_ngrams[ngram] = count
                
        return Counter(pmi_ngrams)

    def _build_dependencies(self, text: str) -> Counter:
        doc = self.nlp(text)
        deps = Counter()
        
        for sent in doc.sents:
            for token in sent:
                if token.is_punct or token.is_space or token.is_digit:
                    continue
                
                head = token.head
                if head == token:
                    continue
                if head.is_punct or head.is_space or head.is_digit:
                    continue
                
                head_norm = self._get_normal_form(head.text)
                dep_norm = self._get_normal_form(token.text)
                
                if not head_norm or not dep_norm:
                    continue
                    
                key = f"{head_norm} -> {dep_norm}"
                deps[key] += 1
                
        return deps

    def vectorize_text(self, text: str) -> Dict[str, Dict]:
        tokens = self._tokenize(text)
        lemmas = [self._get_normal_form(t) for t in tokens]
        
        return {
            "word_forms": self._make_vector(Counter(tokens)),
            "lemmas": self._make_vector(Counter(lemmas)),
            "ngrams": self._make_vector(self._build_ngrams(lemmas)),
            "dependencies": self._make_vector(self._build_dependencies(text)),
        }

    @staticmethod
    def _make_vector(counter: Counter) -> Dict[str, object]:
        return {
            "count": sum(counter.values()),
            "unique_count": len(counter),
            "vector": dict(sorted(counter.items()))
        }


def main():
    script_dir = Path(__file__).resolve().parent
    texts_dir = script_dir.parents[2] / "тексты"
    results_dir = script_dir / "results"
    results_dir.mkdir(exist_ok=True)

    if not texts_dir.exists():
        print(f"Папка с текстами не найдена: {texts_dir}")
        sys.exit(1)

    vectorizer = TextVectorizer()
    
    all_texts: Dict[Tuple[str, str], str] = {}
    theme_dirs = sorted([d for d in texts_dir.iterdir() if d.is_dir()])
    
    for theme_dir in theme_dirs:
        theme_name = theme_dir.name
        file_paths = sorted([p for p in theme_dir.iterdir() if p.is_file()])
        
        for file_path in file_paths:
            text = vectorizer._read_file(file_path)
            if text.strip():
                all_texts[(theme_name, file_path.name)] = text
            else:
                print(f"Предупреждение: файл {file_path.name} в теме {theme_name} пуст или не прочитан")

    for theme_dir in theme_dirs:
        theme_name = theme_dir.name
        print(f"\nОбработка темы: {theme_name}")
        
        theme_out_dir = results_dir / theme_name
        theme_out_dir.mkdir(parents=True, exist_ok=True)
        
        cluster_texts = []
        
        file_paths = sorted([p for p in theme_dir.iterdir() if p.is_file()])
        
        for file_path in file_paths:
            if (theme_name, file_path.name) not in all_texts:
                continue
                
            print(f"  Файл: {file_path.name}")
            text = all_texts[(theme_name, file_path.name)]
            
            vectors = vectorizer.vectorize_text(text)
            
            out_path = theme_out_dir / f"{file_path.stem}.json"
            out_path.write_text(
                json.dumps(vectors, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            
            cluster_texts.append(text)

        if cluster_texts:
            cluster_text = " ".join(cluster_texts)
            cluster_vectors = vectorizer.vectorize_text(cluster_text)
        else:
            cluster_vectors = {
                "word_forms": {"count": 0, "unique_count": 0, "vector": {}},
                "lemmas": {"count": 0, "unique_count": 0, "vector": {}},
                "ngrams": {"count": 0, "unique_count": 0, "vector": {}},
                "dependencies": {"count": 0, "unique_count": 0, "vector": {}},
            }

        cluster_path = theme_out_dir / f"{theme_name}.json"
        cluster_path.write_text(
            json.dumps(cluster_vectors, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print(f"Итог по теме '{theme_name}': файлов={len(cluster_texts)}, "
              f"кластер(леммы)={cluster_vectors['lemmas']['unique_count']} ун., "
              f"n-граммы={cluster_vectors['ngrams']['unique_count']} ун.")


if __name__ == "__main__":
    main()