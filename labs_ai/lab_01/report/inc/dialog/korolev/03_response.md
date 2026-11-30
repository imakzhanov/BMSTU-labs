Для исправления ошибки с индексацией в Natasha и уточнения логики построения векторов (включая разделение ролей для PMI и фильтрацию внутренних рёбер в контексте фраз), обновляем `vec_syntax.py`.

### 1. requirements.txt
Убираем `setuptools`, так как в текущем коде без `MorphVocab` он не требуется.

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

#### `src/vec_syntax.py`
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
    
    # Статистика для PMI: (голова, зависимое, тип)
    relation_stats = Counter()
    # Частоты ролей
    head_freq = Counter()
    dep_freq = Counter()
    
    all_tokens_count = 0
    parsed_docs = []

    # --- Первый проход: сбор статистики ---
    for path, text in corpus.items():
        doc = Doc(text)
        doc.segment(segmenter)
        doc.tag_morph(tagger)
        doc.parse_syntax(syntax_parser)
        parsed_docs.append(doc)
        
        for sent in doc.sents:
            # Создаем словарь {id: token} для текущего предложения
            token_map = {t.id: t for t in sent.tokens}
            
            for token in sent.tokens:
                # head_id "1_0" означает корень, пропускаем ребро к нему
                if token.head_id == "1_0" or token.head_id not in token_map:
                    continue
                
                head_token = token_map[token.head_id]
                h_lemma = get_single_lemma(head_token.text)
                d_lemma = get_single_lemma(token.text)
                rel = token.rel
                
                relation_stats[(h_lemma, d_lemma, rel)] += 1
                head_freq[h_lemma] += 1
                dep_freq[d_lemma] += 1
                all_tokens_count += 1

    # Выделение значимых словосочетаний по PMI
    significant_phrases = set()
    for (h, d, r), freq in relation_stats.items():
        if freq >= 2:
            # PMI = log2( P(h,d,r) / (P(h_as_head) * P(d_as_dep)) )
            p_hdr = freq / all_tokens_count
            p_h = head_freq[h] / all_tokens_count
            p_d = dep_freq[d] / all_tokens_count
            pmi = np.log2(p_hdr / (p_h * p_d + 1e-9))
            if pmi > 1.0:
                significant_phrases.add((h, d, r))

    # --- Второй проход: построение векторов ---
    word_vectors = defaultdict(Counter)
    phrase_vectors = defaultdict(Counter)

    for doc in parsed_docs:
        for sent in doc.sents:
            token_map = {t.id: t for t in sent.tokens}
            
            # Сначала собираем все связи в предложении для быстрого доступа
            # (token_id -> список зависимых)
            adj_list = defaultdict(list)
            for token in sent.tokens:
                if token.head_id in token_map:
                    adj_list[token.head_id].append(token)

            for token in sent.tokens:
                d_lemma = get_single_lemma(token.text)
                
                # 1. Векторы слов (входящий и исходящий контекст)
                # Исходящий: кто зависит от этого слова
                for dep in adj_list[token.id]:
                    rel_dep = dep.rel
                    lemma_dep = get_single_lemma(dep.text)
                    word_vectors[d_lemma][f"out_{rel_dep}:{lemma_dep}"] += 1
                
                # Входящий: от кого зависит это слово
                if token.head_id in token_map:
                    head_token = token_map[token.head_id]
                    rel_head = token.rel
                    lemma_head = get_single_lemma(head_token.text)
                    word_vectors[d_lemma][f"in_{rel_head}:{lemma_head}"] += 1

                # 2. Векторы словосочетаний
                if token.head_id in token_map:
                    head_token = token_map[token.head_id]
                    h_lemma = get_single_lemma(head_token.text)
                    rel = token.rel
                    
                    if (h_lemma, d_lemma, rel) in significant_phrases:
                        phrase_key = f"{h_lemma}-->{rel}-->{d_lemma}"
                        
                        # Собираем внешние связи только для этого конкретного вхождения
                        # Внешние связи головы (кроме текущего зависимого)
                        for dep in adj_list[head_token.id]:
                            if dep.id != token.id:
                                phrase_vectors[phrase_key][f"out_{dep.rel}:{get_single_lemma(dep.text)}"] += 1
                        
                        # Внешние связи зависимого (кроме текущей головы)
                        for dep in adj_list[token.id]:
                            phrase_vectors[phrase_key][f"out_{dep.rel}:{get_single_lemma(dep.text)}"] += 1
                        
                        # Входящая связь к голове (внешняя)
                        if head_token.head_id in token_map:
                            h_head = token_map[head_token.head_id]
                            phrase_vectors[phrase_key][f"in_{head_token.rel}:{get_single_lemma(h_head.text)}"] += 1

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

**Команды запуска:**
```bash
python src/vec_wordforms.py --input input --output output
python src/vec_lemmas.py --input input --output output
python src/vec_ngram.py --input input --output output
python src/vec_syntax.py --input input --output output
```

**Проверка `vec_syntax.py`:**
1. Создайте файл `input/test_syntax.txt`:
   *"Красный кот ест рыбу. Быстрый кот ловит рыбу."*
2. Запустите скрипт.
3. В `output/vec_syntax.json`:
   - Для слова `кот` в `words` должны быть ключи `in_adjmod:красный` и `in_adjmod:быстрый` (входящий контекст), а также `out_nsubj:есть` или `out_nsubj:ловить` (исходящий контекст).
   - Если пара `(есть, рыба, obj)` или `(кот, есть, nsubj)` стала значимой, в `phrases` будет её вектор, содержащий только связи с *другими* словами в этих предложениях (например, для пары `кот -> есть` внешним контекстом будет `adjmod:красный`).