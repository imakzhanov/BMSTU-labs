Создам полный прототип для лабораторной работы по векторизации русскоязычных текстов.

## Дерево файлов

```
project/
├── requirements.txt
├── src/
│   ├── common.py
│   ├── script1_wordforms.py
│   ├── script2_lemmas.py
│   ├── script3_ngrams.py
│   └── script4_syntax.py
```

## requirements.txt

```txt
pymorphy3==2.0.2
spacy==3.7.2
numpy==1.26.2
```

## Установка библиотек и моделей

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_sm
```

## Полный текст файлов

### src/common.py

```python
"""
Общий модуль для чтения корпуса, токенизации и лемматизации.
"""
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple
import pymorphy3


def read_corpus(input_dir: str) -> List[Tuple[str, str]]:
    """
    Читает все .txt файлы из указанной директории.
    
    Args:
        input_dir: Путь к папке с текстовыми файлами
        
    Returns:
        Список кортежей (относительный_путь, содержимое_файла)
    """
    input_path = Path(input_dir)
    documents = []
    
    for txt_file in input_path.rglob("*.txt"):
        rel_path = txt_file.relative_to(input_path)
        with open(txt_file, 'r', encoding='utf-8') as f:
            content = f.read()
        documents.append((str(rel_path), content))
    
    return documents


def tokenize(text: str) -> List[str]:
    """
    Токенизация текста - извлечение слов на русском языке.
    
    Args:
        text: Входной текст
        
    Returns:
        Список токенов (слов)
    """
    # Извлекаем последовательности русских букв
    tokens = re.findall(r'[а-яА-ЯёЁ]+', text)
    return tokens


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """
    Лемматизация списка токенов с помощью pymorphy3.
    
    Args:
        tokens: Список токенов
        
    Returns:
        Список лемм
    """
    morph = pymorphy3.MorphAnalyzer()
    lemmas = []
    
    for token in tokens:
        parsed = morph.parse(token.lower())
        if parsed:
            lemmas.append(parsed[0].normal_form)
        else:
            lemmas.append(token.lower())
    
    return lemmas


def process_documents(input_dir: str) -> Dict[str, Dict[str, List[str]]]:
    """
    Полная обработка корпуса: чтение, токенизация, лемматизация.
    
    Args:
        input_dir: Путь к папке с текстовыми файлами
        
    Returns:
        Словарь {ключ_документа: {"tokens": [...], "lemmas": [...]}}
    """
    documents = read_corpus(input_dir)
    processed = {}
    
    for doc_key, content in documents:
        tokens = tokenize(content)
        lemmas = lemmatize_tokens(tokens)
        
        processed[doc_key] = {
            "tokens": tokens,
            "lemmas": lemmas
        }
    
    return processed
```

### src/script1_wordforms.py

```python
"""
Скрипт 1: Векторы документов по словоформам.
Строит разрежённые векторы частот и TF-IDF для словоформ.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from typing import Dict, List
from common import process_documents


def compute_tf_idf(documents: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    """
    Вычисляет TF-IDF для всех документов.
    
    Args:
        documents: Словарь документов с токенами
        
    Returns:
        Словарь {doc_key: {term: tfidf_value}}
    """
    # Подсчёт документных частот (DF)
    df = Counter()
    total_docs = len(documents)
    
    for doc_data in documents.values():
        unique_terms = set(doc_data["tokens"])
        for term in unique_terms:
            df[term] += 1
    
    # Вычисление TF-IDF для каждого документа
    tfidf_vectors = {}
    
    for doc_key, doc_data in documents.items():
        tokens = doc_data["tokens"]
        term_freq = Counter(tokens)
        total_terms = len(tokens)
        
        tfidf = {}
        for term, freq in term_freq.items():
            # TF = частота термина в документе / общее число терминов
            tf = freq / total_terms
            # IDF = log(общее число документов / DF)
            idf = math.log(total_docs / df[term])
            tfidf[term] = tf * idf
        
        tfidf_vectors[doc_key] = tfidf
    
    return tfidf_vectors


def main():
    parser = argparse.ArgumentParser(description="Векторы документов по словоформам")
    parser.add_argument("--input", required=True, help="Путь к папке с текстовыми файлами")
    parser.add_argument("--output", required=True, help="Путь к выходной папке")
    args = parser.parse_args()
    
    # Обработка корпуса
    documents = process_documents(args.input)
    
    # Приведение к нижнему регистру
    for doc_data in documents.values():
        doc_data["tokens"] = [t.lower() for t in doc_data["tokens"]]
    
    # Вычисление частот и TF-IDF
    freq_vectors = {}
    for doc_key, doc_data in documents.items():
        term_freq = Counter(doc_data["tokens"])
        freq_vectors[doc_key] = dict(term_freq)
    
    tfidf_vectors = compute_tf_idf(documents)
    
    # Формирование результата
    result = {}
    for doc_key in documents.keys():
        result[doc_key] = {
            "freq": freq_vectors[doc_key],
            "tfidf": tfidf_vectors[doc_key]
        }
    
    # Сохранение результата
    output_path = f"{args.output}/wordforms_vectors.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"Результаты сохранены в {output_path}")


if __name__ == "__main__":
    main()
```

### src/script2_lemmas.py

```python
"""
Скрипт 2: Векторы документов по леммам.
Строит разрежённые векторы частот и TF-IDF для лемм.
"""
import argparse
import json
import math
from collections import Counter
from typing import Dict
from common import process_documents


def compute_tf_idf(documents: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    """
    Вычисляет TF-IDF для всех документов по леммам.
    """
    df = Counter()
    total_docs = len(documents)
    
    for doc_data in documents.values():
        unique_terms = set(doc_data["lemmas"])
        for term in unique_terms:
            df[term] += 1
    
    tfidf_vectors = {}
    
    for doc_key, doc_data in documents.items():
        lemmas = doc_data["lemmas"]
        term_freq = Counter(lemmas)
        total_terms = len(lemmas)
        
        tfidf = {}
        for term, freq in term_freq.items():
            tf = freq / total_terms
            idf = math.log(total_docs / df[term])
            tfidf[term] = tf * idf
        
        tfidf_vectors[doc_key] = tfidf
    
    return tfidf_vectors


def main():
    parser = argparse.ArgumentParser(description="Векторы документов по леммам")
    parser.add_argument("--input", required=True, help="Путь к папке с текстовыми файлами")
    parser.add_argument("--output", required=True, help="Путь к выходной папке")
    args = parser.parse_args()
    
    documents = process_documents(args.input)
    
    freq_vectors = {}
    for doc_key, doc_data in documents.items():
        term_freq = Counter(doc_data["lemmas"])
        freq_vectors[doc_key] = dict(term_freq)
    
    tfidf_vectors = compute_tf_idf(documents)
    
    result = {}
    for doc_key in documents.keys():
        result[doc_key] = {
            "freq": freq_vectors[doc_key],
            "tfidf": tfidf_vectors[doc_key]
        }
    
    output_path = f"{args.output}/lemmas_vectors.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"Результаты сохранены в {output_path}")


if __name__ == "__main__":
    main()
```

### src/script3_ngrams.py

```python
"""
Скрипт 3: Векторы слов по n-граммному контексту.
Строит контекст слова по соседним леммам в окне.
Выделяет неслучайные словосочетания по PMI.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple
from common import process_documents


def compute_pmi(word1: str, word2: str, cooccurrence: int, 
                freq1: int, freq2: int, total_pairs: int) -> float:
    """
    Вычисляет Pointwise Mutual Information (PMI).
    PMI = log2(P(word1, word2) / (P(word1) * P(word2)))
    """
    if cooccurrence == 0 or freq1 == 0 or freq2 == 0:
        return 0.0
    
    p_joint = cooccurrence / total_pairs
    p1 = freq1 / total_pairs
    p2 = freq2 / total_pairs
    
    if p1 == 0 or p2 == 0:
        return 0.0
    
    return math.log2(p_joint / (p1 * p2))


def extract_collocations(documents: Dict[str, Dict], 
                        window_size: int = 2, 
                        min_freq: int = 2, 
                        min_pmi: float = 1.0) -> List[Tuple[str, str]]:
    """
    Извлекает неслучайные словосочетания по PMI.
    
    Args:
        documents: Словарь документов
        window_size: Размер окна контекста
        min_freq: Минимальная частота совместного появления
        min_pmi: Минимальное значение PMI
        
    Returns:
        Список словосочетаний (word1, word2)
    """
    # Подсчёт частот и совместных появлений
    word_freq = Counter()
    cooccurrence = Counter()
    total_pairs = 0
    
    for doc_data in documents.values():
        lemmas = doc_data["lemmas"]
        
        # Подсчёт частот слов
        for lemma in lemmas:
            word_freq[lemma] += 1
        
        # Подсчёт совместных появлений в окне
        for i, word in enumerate(lemmas):
            for j in range(i + 1, min(i + window_size + 1, len(lemmas))):
                pair = tuple(sorted([word, lemmas[j]]))
                cooccurrence[pair] += 1
                total_pairs += 1
    
    # Выделение неслучайных словосочетаний
    collocations = []
    for (word1, word2), count in cooccurrence.items():
        if count >= min_freq:
            pmi = compute_pmi(word1, word2, count, 
                            word_freq[word1], word_freq[word2], total_pairs)
            if pmi >= min_pmi:
                collocations.append((word1, word2))
    
    return collocations


def build_context_vectors(documents: Dict[str, Dict], 
                         collocations: List[Tuple[str, str]], 
                         window_size: int = 2) -> Dict[str, Dict[str, int]]:
    """
    Строит векторы контекста для слов и словосочетаний.
    """
    # Создание множества словосочетаний для быстрого поиска
    collocation_set = set()
    for w1, w2 in collocations:
        collocation_set.add(f"{w1}_{w2}")
        collocation_set.add(f"{w2}_{w1}")
    
    # Словари для векторов
    word_vectors = defaultdict(Counter)
    collocation_vectors = defaultdict(Counter)
    
    for doc_data in documents.values():
        lemmas = doc_data["lemmas"]
        
        # Контекст для отдельных слов
        for i, word in enumerate(lemmas):
            for j in range(max(0, i - window_size), min(len(lemmas), i + window_size + 1)):
                if i != j:
                    context_word = lemmas[j]
                    word_vectors[word][context_word] += 1
        
        # Контекст для словосочетаний
        for i in range(len(lemmas) - 1):
            bigram = f"{lemmas[i]}_{lemmas[i+1]}"
            if bigram in collocation_set:
                # Контекст слева
                for j in range(max(0, i - window_size), i):
                    collocation_vectors[bigram][lemmas[j]] += 1
                # Контекст справа
                for j in range(i + 2, min(len(lemmas), i + 2 + window_size)):
                    collocation_vectors[bigram][lemmas[j]] += 1
    
    # Преобразование в обычные словари
    result = {}
    for word, context in word_vectors.items():
        result[word] = dict(context)
    
    for collocation, context in collocation_vectors.items():
        result[collocation] = dict(context)
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Векторы слов по n-граммному контексту")
    parser.add_argument("--input", required=True, help="Путь к папке с текстовыми файлами")
    parser.add_argument("--output", required=True, help="Путь к выходной папке")
    parser.add_argument("--window", type=int, default=2, help="Размер окна контекста")
    parser.add_argument("--min-freq", type=int, default=2, help="Минимальная частота словосочетания")
    parser.add_argument("--min-pmi", type=float, default=1.0, help="Минимальное значение PMI")
    args = parser.parse_args()
    
    documents = process_documents(args.input)
    
    # Извлечение словосочетаний
    collocations = extract_collocations(documents, args.window, args.min_freq, args.min_pmi)
    
    # Построение векторов контекста
    vectors = build_context_vectors(documents, collocations, args.window)
    
    # Сохранение результата
    output_path = f"{args.output}/ngrams_vectors.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(vectors, f, ensure_ascii=False, indent=2)
    
    print(f"Найдено словосочетаний: {len(collocations)}")
    print(f"Результаты сохранены в {output_path}")


if __name__ == "__main__":
    main()
```

### src/script4_syntax.py

```python
"""
Скрипт 4: Векторы слов по синтаксическим зависимостям.
Строит контекст по связям в синтаксическом дереве.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple
import spacy
from common import process_documents


def load_spacy_model():
    """Загружает модель spaCy для русского языка."""
    try:
        return spacy.load("ru_core_news_sm")
    except OSError:
        raise RuntimeError(
            "Модель spaCy 'ru_core_news_sm' не найдена. "
            "Установите её командой: python -m spacy download ru_core_news_sm"
        )


def compute_pmi(word1: str, word2: str, cooccurrence: int,
                freq1: int, freq2: int, total_pairs: int) -> float:
    """Вычисляет PMI."""
    if cooccurrence == 0 or freq1 == 0 or freq2 == 0:
        return 0.0
    
    p_joint = cooccurrence / total_pairs
    p1 = freq1 / total_pairs
    p2 = freq2 / total_pairs
    
    if p1 == 0 or p2 == 0:
        return 0.0
    
    return math.log2(p_joint / (p1 * p2))


def extract_syntax_collocations(documents: Dict[str, Dict], nlp,
                               min_freq: int = 2, 
                               min_pmi: float = 1.0) -> List[Tuple[str, str, str]]:
    """
    Извлекает неслучайные словосочетания по синтаксическим зависимостям.
    
    Returns:
        Список кортежей (head_lemma, dep_lemma, dep_type)
    """
    nlp.max_length = 1000000
    
    word_freq = Counter()
    cooccurrence = Counter()
    total_pairs = 0
    
    # Обработка документов через spaCy
    for doc_data in documents.values():
        tokens = doc_data["tokens"]
        text = " ".join(tokens)
        doc = nlp(text)
        
        # Подсчёт частот лемм
        for token in doc:
            if token.is_alpha:
                word_freq[token.lemma_] += 1
        
        # Подсчёт совместных появлений по синтаксическим связям
        for token in doc:
            if token.is_alpha and token.head.is_alpha:
                head_lemma = token.head.lemma_
                dep_lemma = token.lemma_
                dep_type = token.dep_
                
                # Упорядоченная пара для статистики
                pair = tuple(sorted([head_lemma, dep_lemma]))
                cooccurrence[(pair, dep_type)] += 1
                total_pairs += 1
    
    # Выделение неслучайных словосочетаний
    collocations = []
    for (pair, dep_type), count in cooccurrence.items():
        if count >= min_freq:
            word1, word2 = pair
            pmi = compute_pmi(word1, word2, count,
                            word_freq[word1], word_freq[word2], total_pairs)
            if pmi >= min_pmi:
                collocations.append((word1, word2, dep_type))
    
    return collocations


def build_syntax_vectors(documents: Dict[str, Dict], nlp,
                        collocations: List[Tuple[str, str, str]]) -> Dict[str, Dict[str, int]]:
    """
    Строит векторы контекста по синтаксическим зависимостям.
    """
    # Создание множества словосочетаний
    collocation_set = set()
    for w1, w2, dep_type in collocations:
        collocation_set.add((w1, w2, dep_type))
        collocation_set.add((w2, w1, dep_type))
    
    word_vectors = defaultdict(Counter)
    collocation_vectors = defaultdict(Counter)
    
    nlp.max_length = 1000000
    
    for doc_data in documents.values():
        tokens = doc_data["tokens"]
        text = " ".join(tokens)
        doc = nlp(text)
        
        for token in doc:
            if token.is_alpha and token.head.is_alpha:
                head_lemma = token.head.lemma_
                dep_lemma = token.lemma_
                dep_type = token.dep_
                
                # Контекст для головы
                context_key = f"{dep_type}:{dep_lemma}"
                word_vectors[head_lemma][context_key] += 1
                
                # Контекст для зависимого слова
                context_key = f"{dep_type}:{head_lemma}"
                word_vectors[dep_lemma][context_key] += 1
                
                # Контекст для словосочетания
                pair = (head_lemma, dep_lemma, dep_type)
                if pair in collocation_set:
                    collocation_key = f"{head_lemma}_{dep_lemma}"
                    # Добавляем контекст от других слов
                    if token.head.head.is_alpha:
                        context = token.head.head.lemma_
                        collocation_vectors[collocation_key][context] += 1
    
    # Преобразование в обычные словари
    result = {}
    for word, context in word_vectors.items():
        result[word] = dict(context)
    
    for collocation, context in collocation_vectors.items():
        result[collocation] = dict(context)
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Векторы слов по синтаксическим зависимостям")
    parser.add_argument("--input", required=True, help="Путь к папке с текстовыми файлами")
    parser.add_argument("--output", required=True, help="Путь к выходной папке")
    parser.add_argument("--min-freq", type=int, default=2, help="Минимальная частота словосочетания")
    parser.add_argument("--min-pmi", type=float, default=1.0, help="Минимальное значение PMI")
    args = parser.parse_args()
    
    nlp = load_spacy_model()
    documents = process_documents(args.input)
    
    # Извлечение словосочетаний
    collocations = extract_syntax_collocations(documents, nlp, args.min_freq, args.min_pmi)
    
    # Построение векторов
    vectors = build_syntax_vectors(documents, nlp, collocations)
    
    # Сохранение результата
    output_path = f"{args.output}/syntax_vectors.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(vectors, f, ensure_ascii=False, indent=2)
    
    print(f"Найдено словосочетаний: {len(collocations)}")
    print(f"Результаты сохранены в {output_path}")


if __name__ == "__main__":
    main()
```

## Схемы JSON результатов

### 1. wordforms_vectors.json (Скрипт 1)

```json
{
  "document1.txt": {
    "freq": {
      "слово1": 5,
      "слово2": 3
    },
    "tfidf": {
      "слово1": 0.025,
      "слово2": 0.015
    }
  }
}
```

**Значение координаты:**
- `freq`: Частота словоформы в документе (количество вхождений)
- `tfidf`: TF-IDF вес = (частота в документе / общее число слов) × log(всего документов / документов с этим словом)

### 2. lemmas_vectors.json (Скрипт 2)

```json
{
  "document1.txt": {
    "freq": {
      "идти": 5,
      "дом": 3
    },
    "tfidf": {
      "идти": 0.025,
      "дом": 0.015
    }
  }
}
```

**Значение координаты:**
- `freq`: Частота леммы в документе
- `tfidf`: TF-IDF вес для леммы

### 3. ngrams_vectors.json (Скрипт 3)

```json
{
  "идти": {
    "дом": 3,
    "работа": 2
  },
  "красивый_дом": {
    "большой": 1,
    "старый": 2
  }
}
```

**Значение координаты:**
- Ключ верхнего уровня: лемма или словосочетание (формат "лемма1_лемма2")
- Значение: Частота появления контекстной леммы в окне размера 2 вокруг целевого слова/словосочетания

### 4. syntax_vectors.json (Скрипт 4)

```json
{
  "идти": {
    "nsubj:дом": 3,
    "obj:работа": 2
  },
  "красивый_дом": {
    "большой": 1
  }
}
```

**Значение координаты:**
- Ключ верхнего уровня: лемма или словосочетание
- Значение для отдельных слов: Частота синтаксической связи (формат "тип_зависимости:лемма")
- Значение для словосочетаний: Частота появления контекстной леммы

## Команды запуска

```bash
# Скрипт 1: Векторы по словоформам
python src/script1_wordforms.py --input input --output output

# Скрипт 2: Векторы по леммам
python src/script2_lemmas.py --input input --output output

# Скрипт 3: Векторы по n-граммному контексту
python src/script3_ngrams.py --input input --output output --window 2 --min-freq 2 --min-pmi 1.0

# Скрипт 4: Векторы по синтаксическим зависимостям
python src/script4_syntax.py --input input --output output --min-freq 2 --min-pmi 1.0
```

## Проверка результатов

Создайте тестовый корпус:

```bash
mkdir -p input
echo "Красивый дом стоит на горе. Дом очень большой." > input/test1.txt
echo "Я иду домой. Домой идти далеко." > input/test2.txt
```

Запустите все скрипты последовательно:

```bash
python src/script1_wordforms.py --input input --output output
python src/script2_lemmas.py --input input --output output
python src/script3_ngrams.py --input input --output output
python src/script4_syntax.py --input input --output output
```

Проверьте результаты:

```bash
# Просмотр результатов
cat output/wordforms_vectors.json
cat output/lemmas_vectors.json
cat output/ngrams_vectors.json
cat output/syntax_vectors.json
```

**Ожидаемые результаты:**
- `wordforms_vectors.json`: Разные формы слов "дом", "дома", "домой" будут отдельными ключами
- `lemmas_vectors.json`: Все формы слова "дом" приведутся к лемме "дом"
- `ngrams_vectors.json`: Будут найдены словосочетания типа "красивый_дом" с высоким PMI
- `syntax_vectors.json`: Будут выделены синтаксические связи с типами зависимостей (nsubj, obj и т.д.)