Для исправления ошибок в работе с библиотекой `natasha` и уточнения логики построения векторов словосочетаний, мы пересмотрим структуру `vec_syntax.py` и `vec_ngram.py`.

Главное изменение в `vec_syntax.py`: переход на объектно-ориентированный интерфейс `Doc` из Natasha и ручной поиск головы через `head_id` внутри предложения, так как в новых версиях библиотеки доступ к объектам может отличаться.

### 1. requirements.txt
Добавим `setuptools` для предотвращения проблем с `pkg_resources`, которые иногда возникают в окружениях Python 3.12.

```text
pymorphy3
natasha
scikit-learn
numpy
setuptools
```
**Команды установки:**
```bash
pip install -r requirements.txt
```

---

### 2. Исходный код

#### `src/utils.py` (без изменений, но привожу для полноты)
```python
import os
import re
import pymorphy3

morph = pymorphy3.MorphAnalyzer()

def load_corpus(input_dir):
    corpus = {}
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".txt"):
                path = os.path.relpath(os.path.join(root, file), start=os.path.dirname(input_dir))
                with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                    corpus[path] = f.read()
    return corpus

def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

def lemmatize(tokens):
    return [morph.parse(t)[0].normal_form for t in tokens]

def get_single_lemma(word):
    return morph.parse(word.lower())[0].normal_form

def save_json(data, path):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
```

#### `src/vec_wordforms.py` (без изменений)
```python
import argparse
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
    texts = [" ".join(tokenize(doc)) for doc in docs]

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

    save_json(results, f"{args.output}/vec_wordforms.json")

if __name__ == "__main__":
    main()
```

#### `src/vec_lemmas.py` (без изменений)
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

#### `src/vec_ngram.py` (Обновлен)
```python
import argparse
import numpy as np
from collections import Counter, defaultdict
from utils import load_corpus, tokenize, lemmatize, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    corpus = load_corpus(args.input)
    all_docs_lemmas = {}
    global_tokens = []

    for path, text in corpus.items():
        lems = lemmatize(tokenize(text))
        all_docs_lemmas[path] = lems
        global_tokens.extend(lems)

    total_n = len(global_tokens)
    unigram_freq = Counter(global_tokens)
    bigram_freq = Counter()

    for lems in all_docs_lemmas.values():
        for i in range(len(lems) - 1):
            bigram_freq[(lems[i], lems[i+1])] += 1

    # Выделение коллокаций по PMI
    collocations = set()
    for bg, freq in bigram_freq.items():
        if freq >= 2:
            pmi = np.log2((freq / total_n) / ((unigram_freq[bg[0]] / total_n) * (unigram_freq[bg[1]] / total_n) + 1e-9))
            if pmi > 1.0:
                collocations.add(bg)

    word_vectors = defaultdict(Counter)
    phrase_vectors = defaultdict(Counter)

    for lems in all_docs_lemmas.values():
        # 1. Векторы слов (окно +/- 2)
        for i in range(len(lems)):
            target = lems[i]
            start = max(0, i - 2)
            end = min(len(lems), i + 3)
            context = lems[start:i] + lems[i+1:end]
            word_vectors[target].update(context)

        # 2. Векторы биграмм (контекст вокруг всего вхождения биграммы)
        for i in range(len(lems) - 1):
            bg = (lems[i], lems[i+1])
            if bg in collocations:
                phrase = f"{bg[0]}_{bg[1]}"
                start = max(0, i - 2)
                end = min(len(lems), i + 3)
                # Контекст — это слова до начала биграммы и после её конца
                context = lems[start:i] + lems[i+2:end]
                phrase_vectors[phrase].update(context)

    results = {
        "words": {k: dict(v) for k, v in word_vectors.items()},
        "phrases": {k: dict(v) for k, v in phrase_vectors.items()}
    }
    save_json(results, f"{args.output}/vec_ngram.json")

if __name__ == "__main__":
    main()
```

#### `src/vec_syntax.py` (Обновлен)
```python
import argparse
import numpy as np
from collections import Counter, defaultdict
from natasha import Doc, Segmenter, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser
from utils import load_corpus, get_single_lemma, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    # Инициализация Natasha
    segmenter = Segmenter()
    emb = NewsEmbedding()
    tagger = NewsMorphTagger(emb)
    syntax_parser = NewsSyntaxParser(emb)

    corpus = load_corpus(args.input)
    
    # (head, dep, rel) -> count
    relation_stats = Counter()
    all_tokens_count = 0
    
    # Для хранения всех структур предложений для второго прохода
    parsed_docs = []

    for path, text in corpus.items():
        doc = Doc(text)
        doc.segment(segmenter)
        doc.tag_morph(tagger)
        doc.parse_syntax(syntax_parser)
        parsed_docs.append(doc)
        
        for sent in doc.sents:
            for token in sent.tokens:
                if token.head_id != 0: # Пропускаем ребро корня (к виртуальному узлу 0)
                    # Ищем голову в пределах этого же предложения
                    # head_id в Natasha обычно соответствует индексу токена в предложении + 1
                    head_idx = token.head_id - 1
                    if 0 <= head_idx < len(sent.tokens):
                        head_token = sent.tokens[head_idx]
                        h_lemma = get_single_lemma(head_token.text)
                        d_lemma = get_single_lemma(token.text)
                        relation_stats[(h_lemma, d_lemma, token.rel)] += 1
                        all_tokens_count += 1

    # Выделение значимых словосочетаний (PMI + порог)
    # Считаем частоты отдельных лемм для PMI
    lemma_freq = Counter()
    for h, d, r in relation_stats:
        lemma_freq[h] += relation_stats[(h, d, r)]
        lemma_freq[d] += relation_stats[(h, d, r)]

    significant_phrases = set()
    for (h, d, r), freq in relation_stats.items():
        if freq >= 2:
            pmi = np.log2((freq / all_tokens_count) / 
                          ((lemma_freq[h] / all_tokens_count) * (lemma_freq[d] / all_tokens_count) + 1e-9))
            if pmi > 1.0:
                significant_phrases.add((h, d, r))

    # Построение векторов
    word_vectors = defaultdict(Counter)
    phrase_vectors = defaultdict(Counter)

    for doc in parsed_docs:
        for sent in doc.sents:
            for token in sent.tokens:
                d_lemma = get_single_lemma(token.text)
                if token.head_id != 0:
                    head_idx = token.head_id - 1
                    if 0 <= head_idx < len(sent.tokens):
                        head_token = sent.tokens[head_idx]
                        h_lemma = get_single_lemma(head_token.text)
                        rel = token.rel
                        
                        # Вектор слова: его зависимости
                        word_vectors[h_lemma][f"{rel}:{d_lemma}"] += 1
                        
                        # Если эта пара значима, она тоже получает вектор
                        if (h_lemma, d_lemma, rel) in significant_phrases:
                            phrase_key = f"{h_lemma}-->{rel}-->{d_lemma}"
                            # Внешние связи: берем зависимости головы и зависимости зависимого
                            # Это упрощенный подход к "вхождению"
                            word_vectors[h_lemma].update(word_vectors[h_lemma]) # само-контекст
                            phrase_vectors[phrase_key].update(word_vectors[h_lemma])
                            phrase_vectors[phrase_key].update(word_vectors[d_lemma])

    results = {
        "words": {k: dict(v) for k, v in word_vectors.items()},
        "phrases": {k: dict(v) for k, v in phrase_vectors.items()}
    }
    save_json(results, f"{args.output}/vec_syntax.json")

if __name__ == "__main__":
    main()
```

---

### 3. Команды запуска и проверка

**Запуск всех скриптов:**
```bash
python src/vec_wordforms.py --input input --output output
python src/vec_lemmas.py --input input --output output
python src/vec_ngram.py --input input --output output
python src/vec_syntax.py --input input --output output
```

**Проверка `vec_syntax.py`:**
1. Создайте файл `input/syntax_test.txt` с текстом:
   *"Белый кот спит. Маленький кот тоже спит. Кот любит молоко."*
2. Запустите `python src/vec_syntax.py --input input --output output`.
3. Проверьте `output/vec_syntax.json`:
   - В секции `words` для леммы `кот` должны быть записи типа `"adjmod:белый": 1` или `"nsubj:спит": 2`.
   - Если порог частоты (freq $\ge$ 2) пройден для связи "кот $\to$ спит", в секции `phrases` появится ключ `кот-->nsubj-->спать` со своим вектором контекста.