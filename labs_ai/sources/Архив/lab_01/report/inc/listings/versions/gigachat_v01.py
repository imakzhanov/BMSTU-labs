import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import docx
import odf.text
import odf.opendocument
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
        
        # Регулярное выражение для токенов: русские слова (включая ё) с возможным дефисом внутри
        self.token_re = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.IGNORECASE)

    def _load_spacy(self):
        """Загружает модель spaCy, проверяя её наличие."""
        try:
            self.nlp = spacy.load("ru_core_news_sm")
        except OSError:
            print(
                "Ошибка: модель spaCy 'ru_core_news_sm' не найдена. "
                "Выполните: python -m spacy download ru_core_news_sm"
            )
            sys.exit(1)

    def _read_file(self, path: Path) -> str:
        """Читает файл в зависимости от расширения, перебирая кодировки."""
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
            doc = docx.Document(path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            tables = []
            for table in doc.tables:
                for row in table.rows:
                    cells_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells_text:
                        tables.append(" ".join(cells_text))
            text = "\n".join(paragraphs + tables)
            
        elif path.suffix.lower() == ".odt":
            try:
                doc = odf.opendocument.load(path)
                paragraphs = []
                for para in doc.getElementsByType(odf.text.P):
                    text_content = "".join(node.data for node in para.childNodes if isinstance(node, odf.text.Span) or isinstance(node, odf.text.P))
                    if text_content.strip():
                        paragraphs.append(text_content.strip())
                headers = []
                for header in doc.getElementsByType(odf.text.H):
                    text_content = "".join(node.data for node in header.childNodes if isinstance(node, odf.text.Span) or isinstance(node, odf.text.P))
                    if text_content.strip():
                        headers.append(text_content.strip())
                text = "\n".join(paragraphs + headers)
            except (etree.XMLSyntaxError, AttributeError):
                text = ""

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

    def _tokenize(self, text: str) -> List[str]:
        """Извлекает токены согласно правилам (русские слова, дефисы, нижний регистр)."""
        return [match.group(0).lower() for match in self.token_re.finditer(text)]

    def _get_normal_form(self, token: str) -> str:
        """Приводит слово к начальной форме через pymorphy3 (первый разбор)."""
        parse: Parse = self.morph.parse(token)[0]
        return parse.normal_form

    def _build_ngrams(self, lemmas: List[str]) -> Counter:
        """Строит вектор n-грамм с фильтрацией по частоте и PMI."""
        unigrams = lemmas
        bigrams = [f"{lemmas[i]} {lemmas[i+1]}" for i in range(len(lemmas) - 1)]
        trigrams = [f"{lemmas[i]} {lemmas[i+1]} {lemmas[i+2]}" for i in range(len(lemmas) - 2)]
        
        counts = Counter(unigrams + bigrams + trigrams)
        
        # Фильтр по минимальной частоте для биграмм и триграмм
        filtered = {k: v for k, v in counts.items() if len(k.split()) == 1 or v >= 2}
        
        # Пересчет вероятностей для PMI на основе отфильтрованных данных
        total_count = sum(filtered.values())
        if total_count == 0:
            return Counter()
            
        unigram_probs = {}
        for k, v in filtered.items():
            if len(k.split()) == 1:
                unigram_probs[k] = v / total_count
                
        pmi_ngrams = {}
        for ngram, count in filtered.items():
            parts = ngram.split()
            if len(parts) < 2:
                pmi_ngrams[ngram] = count
                continue
                
            p_ngram = count / total_count
            p_parts = 1.0
            for part in parts:
                p_parts *= unigram_probs.get(part, 1e-10)
                
            pmi = (p_ngram / p_parts) if p_parts > 0 else 0
            if pmi >= 1.0:
                pmi_ngrams[ngram] = count
                
        return Counter(pmi_ngrams)

    def _build_dependencies(self, text: str) -> Counter:
        """Строит вектор зависимостей 'голова -> зависимое' на основе spaCy и pymorphy3."""
        doc = self.nlp(text)
        deps = Counter()
        
        for sent in doc.sents:
            for token in sent:
                if token.is_punct or token.is_space or token.is_digit:
                    continue
                
                head = token.head
                if head == token:  # Корень предложения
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
        """Строит 4 вектора для одного текста."""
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
        """Формирует структуру вектора с итоговыми счетчиками."""
        return {
            "count": sum(counter.values()),
            "unique_count": len(counter),
            "vector": dict(sorted(counter.items()))
        }


def process_file(path: Path, vectorizer: TextVectorizer) -> Dict[str, Dict]:
    """Читает файл и возвращает его векторы."""
    try:
        text = vectorizer._read_file(path)
        if not text.strip():
            return None
        return vectorizer.vectorize_text(text)
    except Exception as e:
        print(f"Ошибка при обработке файла {path.name}: {e}")
        return None


def process_theme(theme_path: Path, vectorizer: TextVectorizer, results_dir: Path) -> Dict[str, Dict]:
    """Обрабатывает все файлы темы и строит вектор кластера."""
    theme_name = theme_path.name
    print(f"\nОбработка темы: {theme_name}")
    
    file_paths = sorted([p for p in theme_path.iterdir() if p.is_file()])
    theme_texts: List[str] = []
    file_vectors: Dict[str, Dict] = {}

    for file_path in file_paths:
        print(f"  Файл: {file_path.name}")
        vectors = process_file(file_path, vectorizer)
        if vectors is None:
            continue
            
        file_vectors[file_path.stem] = vectors
        
        # Собираем текст для пересборки кластера
        text = vectorizer._read_file(file_path)
        if text.strip():
            theme_texts.append(text)

    # Сохраняем векторы отдельных файлов
    theme_out_dir = results_dir / theme_name
    theme_out_dir.mkdir(parents=True, exist_ok=True)
    
    for fname, vectors in file_vectors.items():
        out_path = theme_out_dir / f"{fname}.json"
        out_path.write_text(
            json.dumps(vectors, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    # Строим и сохраняем вектор кластера
    cluster_text = " ".join(theme_texts)
    cluster_vectors = vectorizer.vectorize_text(cluster_text)
    
    cluster_path = theme_out_dir / f"{theme_name}.json"
    cluster_path.write_text(
        json.dumps(cluster_vectors, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"Итог по теме '{theme_name}': файлов={len(file_vectors)}, "
          f"кластер(леммы)={cluster_vectors['lemmas']['unique_count']} ун., "
          f"n-граммы={cluster_vectors['ngrams']['unique_count']} ун.")
    
    return cluster_vectors


def main():
    script_dir = Path(__file__).resolve().parent
    texts_dir = script_dir.parent / "тексты"
    results_dir = script_dir / "results"
    results_dir.mkdir(exist_ok=True)

    if not texts_dir.exists():
        print(f"Папка с текстами не найдена: {texts_dir}")
        sys.exit(1)

    vectorizer = TextVectorizer()
    theme_dirs = sorted([d for d in texts_dir.iterdir() if d.is_dir()])

    for theme_dir in theme_dirs:
        process_theme(theme_dir, vectorizer, results_dir)


if __name__ == "__main__":
    main()
