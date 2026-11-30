Для реализации данного прототипа мы будем использовать `scikit-learn` для расчета TF-IDF, `pymorphy3` для лемматизации и `natasha` для синтаксического анализа (она лучше подходит для русского языка, чем стандартный spaCy без тяжелых моделей).

### Дерево файлов
```text
.
├── input/               # Папка с .txt файлами (создается пользователем)
├── output/              # Папка для результатов (создается автоматически)
├── requirements.txt     # Зависимости проекта
└── src/
    ├── __init__.py
    ├── utils.py         # Общий модуль: чтение, токенизация, лемматизация
    ├── vec_wordforms.py  # Скрипт 1: Векторы по словоформам
    ├── vec_lemmas.py     # Скрипт 2: Векторы по леммам
    ├── vec_ngram.py      # Скрипт 3: Векторы по n-граммному контексту (PMI)
    └── vec_syntax.py     # Скрипт 4: Векторы по синтаксическим связям
```

---

### 1. requirements.txt
```text
pymorphy3
natasha
scikit-learn
numpy
```

**Команды установки:**
```bash
pip install -r requirements.txt
```

---

### 2. Исходный код

#### `src/utils.py`
Общий модуль для работы с текстами.
```python
import os
import re
import pymorphy3

morph = pymorphy3.MorphAnalyzer()

def load_corpus(input_dir):
    """Читает все .txt файлы в папке и возвращает словарь {путь: текст}."""
    corpus = {}
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".txt"):
                path = os.path.relpath(os.path.join(root, file), start=os.path.dirname(input_dir))
                with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                    corpus[path] = f.read()
    return corpus

def tokenize(text):
    """Простая токенизация по словам."""
    return re.findall(r'\b\w+\b', text.lower())

def lemmatize(tokens):
    """Приведение токенов к нормальной форме."""
    return [morph.parse(t)[0].normal_form for t in tokens]

def save_json(data, path):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
```

#### `src/vec_wordforms.py`
```python
import argparse
import json
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from utils import load_corpus, tokenize, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    corpus_dict = load_corpus(args.input)
    docs = list(corpus_dict.values())
    paths = list(corpus_dict.keys())
    
    # Тексты в виде строк для sklearn
    texts = [" ".join(tokenize(doc)) for doc in docs]

    cv = CountVectorizer()
    tfidf = TfidfVectorizer()
    
    counts = cv.fit_transform(texts)
    tfidf_matrix = tfidf.fit_transform(texts)
    
    vocab = cv.get_feature_names_out()
    results = {}

    for i, path in enumerate(paths):
        # Сохраняем только ненулевые значения (разреженный вектор)
        count_vec = {vocab[idx]: float(val) for idx, val in zip(counts[i].indices, counts[i].data)}
        tfidf_vec = {vocab[idx]: float(val) for idx, val in zip(tfidf_matrix[i].indices, tfidf_matrix[i].data)}
        results[path] = {"counts": count_vec, "tfidf": tfidf_vec}

    save_json(results, f"{args.output}/vec_wordforms.json")

if __name__ == "__main__":
    main()
```

#### `src/vec_lemmas.py`
```python
import argparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from utils import load_corpus, tokenize, lemmatize, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    corpus_dict = load_corpus(args.input)
    paths = list(corpus_dict.keys())
    
    # Лемматизация каждого документа
    texts = [" ".join(lemmatize(tokenize(doc))) for doc in corpus_dict.values()]

    cv = CountVectorizer()
    tfidf = TfidfVectorizer()
    
    counts = cv.fit_transform(texts)
    tfidf_matrix = tfidf.fit_transform(texts)
    
    vocab = cv.get_feature_names_out()
    results = {}

    for i, path in enumerate(paths):
        count_vec = {vocab[idx]: float(val) for idx, val in zip(counts[i].indices, counts[i].data)}
        tfidf_vec = {vocab[idx]: float(val) for idx, val in zip(tfidf_matrix[i].indices, tfidf_matrix[i].data)}
        results[path] = {"counts": count_vec, "tfidf": tfidf_vec}

    save_json(results, f"{args.output}/vec_lemmas.json")

if __name__ == "__main__":
    main()
```

#### `src/vec_ngram.py`
```python
import argparse
import numpy as np
from collections import Counter, defaultdict
from utils import load_corpus, tokenize, lemmatize, save_json

def calculate_pmi(word, phrase, word_freq, phrase_freq, total_tokens):
    # P(x,y) / (P(x) * P(y))
    #--
    p_xy = phrase_freq / total_tokens
    p_x = word_freq / total_tokens
    p_y = phrase_freq / total_tokens # Упрощенно для биграмм
    # Для реального PMI нужно считать частоту каждого слова в биграмме отдельно
    return np.log2(p_xy / (p_x * p_y + 1e-9))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    corpus = load_corpus(args.input)
    all_lemmas = []
    doc_lemmas = {}

    for path, text in corpus.items():
        lems = lemmatize(tokenize(text))
        doc_lemmas[path] = lems
        all_lemmas.extend(lems)

    total_tokens = len(all_lemmas)
    unigram_freq = Counter(all_lemmas)
    
    # Сбор биграмм в окне (размер 2)
    bigrams = Counter()
    for lems in doc_lemmas.values():
        for i in range(len(lems) - 1):
            bigrams[(lems[i], lems[i+1])] += 1

    # Отбор неслучайных словосочетаний (Порог частоты > 2 и простой PMI)
    collocations = []
    for bg, freq in bigrams.items():
        if freq > 2:
            # PMI для биграммы (w1, w2)
            pmi = np.log2((freq/total_tokens) / ((unigram_freq[bg[0]]/total_tokens) * (unigram_freq[bg[1]]/total_tokens) + 1e-9))
            if pmi > 1.0:
                collocations.append(bg)

    # Векторизация контекста (окно +/- 2 леммы)
    word_vectors = defaultdict(Counter)
    
    # Объединяем обычные слова и выделенные коллокации в один список сущностей для анализа
    # Для простоты прототипа: считаем контекст для каждого слова по леммам
    for path, lems in doc_lemmas.items():
        for i in range(len(lems)):
            target = lems[i]
            start = max(0, i - 2)
            end = min(len(lems), i + 3)
            context = lems[start:i] + lems[i+1:end]
            for word in context:
                word_vectors[target][word] += 1

    # Добавляем коллокации как отдельные единицы (упрощенно: суммируем контексты компонентов)
    for bg in collocations:
        phrase = "_".join(bg)
        # Контекст фразы = объединение контекстов её слов
        combined_context = Counter()
        for word in bg:
            combined_context.update(word_vectors[word])
        word_vectors[phrase] = combined_context

    # Преобразуем в JSON-формат
    final_results = {k: dict(v) for k, v in word_vectors.items()}
    save_json(final_results, f"{args.output}/vec_ngram.json")

if __name__ == "__main__":
    main()
```

#### `src/vec_syntax.py`
```python
import argparse
from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser
from collections import Counter, defaultdict
from utils import load_corpus, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    # Инициализация Natasha
    segmenter = Segmenter()
    morph_vocab = MorphVocab()
    emb = NewsEmbedding()
    tagger = NewsMorphTagger(emb)
    parser_syntax = NewsSyntaxParser(emb)

    corpus = load_corpus(args.input)
    
    # Хранилище зависимостей: (head_lemma, dep_lemma, type) -> count
    dep_counts = Counter()
    all_tokens_count = 0

    # 1. Сбор статистики зависимостей
    for path, text in corpus.items():
        doc = segmenter.segment(text)
        doc = tagger.tag(doc)
        doc = parser_syntax.parse(doc)
        
        for sent in doc.sents:
            for token in sent.tokens:
                if token.head:
                    head_lemma = token.head.lemma
                    dep_lemma = token.lemma
                    dep_type = token.dep_rel
                    dep_counts[(head_lemma, dep_lemma, dep_type)] += 1
                    all_tokens_count += 1

    # 2. Выделение неслучайных связей (частота > 2)
    # В данном прототипе используем частотный порог как прокси для значимости
    significant_pairs = [pair for pair, count in dep_counts.items() if count > 2]

    # 3. Построение векторов контекста для слов и пар
    # Контекст слова = набор всех его зависимых слов с типами связей
    word_vectors = defaultdict(Counter)
    
    for path, text in corpus.items():
        doc = segmenter.segment(text)
        doc = tagger.tag(doc)
        doc = parser_syntax.parse(doc)
        for sent in doc.sents:
            for token in sent.tokens:
                if token.head:
                    # Голова получает в контекст зависимое слово
                    key = token.head.lemma
                    ctx_val = f"{token.dep_rel}:{token.lemma}"
                    word_vectors[key][ctx_val] += 1

    # Добавляем векторы для значимых словосочетаний (сумма контекстов)
    for pair in significant_pairs:
        phrase = f"{pair[0]}--{pair[1]}"
        combined_ctx = Counter()
        combined_ctx.update(word_vectors[pair[0]])
        combined_ctx.update(word_vectors[pair[1]])
        word_vectors[phrase] = combined_ctx

    final_results = {k: dict(v) for k, v in word_vectors.items()}
    save_json(final_results, f"{args.output}/vec_syntax.json")

if __name__ == "__main__":
    main()
```

---

### 3. Инструкция по запуску

**Подготовка:**
1. Создайте папку `input/` и положите туда несколько `.txt` файлов в кодировке UTF-8.
2. Установите зависимости: `pip install -r requirements.txt`.

**Запуск скриптов:**
```bash
python src/vec_wordforms.py --input input --output output
python src/vec_lemmas.py --input input --output output
python src/vec_ngram.py --input input --output output
python src/vec_syntax.py --input input --output output
```

---

### 4. Описание результатов и проверка

#### Схемы JSON и смысл координат:
1. **`vec_wordforms.json`**: `{ "путь/файл.txt": { "counts": {"слово": частота}, "tfidf": {"слово": вес} } }`
   - *Координата*: Частота слова в документе или его TF-IDF вес.
2. **`vec_lemmas.json`**: `{ "путь/файл.txt": { "counts": {"лемма": частота}, "tfidf": {"лемма": вес} } }`
   - *Координата*: Частота леммы или её TF-IDF вес.
3. **`vec_ngram.json`**: `{ "слово/фраза": { "соседняя_лемма": частота_встречи_рядом } }`
   - *Координата*: Количество раз, когда `соседняя_лемма` встретилась в окне $\pm 2$ вокруг целевого слова/фразы.
4. **`vec_syntax.json`**: `{ "слово/фраза": { "тип_связи:лемма": частота } }`
   - *Координата*: Количество раз, когда слово вступало в связь определенного типа с указанной леммой.

#### Как быстро проверить:
1. Создайте файл `input/test.txt` с текстом: *"Кот сидит на окне. Большой кот любит окно."*
2. Запустите любой скрипт.
3. Откройте соответствующий `.json` в `output/`.
   - В `vec_lemmas.json` вы должны увидеть, что "кот" и "кота" (если бы были) объединились в одну лемму `кот` с частотой 2.
   - В `vec_ngram.json` для слова `кот` в контексте должна появиться лемма `сидеть` или `любить`.
   - В `vec_syntax.json` для слова `кот` должен появиться контекст вида `nsubj:кот` или связь с прилагательным `большой`.