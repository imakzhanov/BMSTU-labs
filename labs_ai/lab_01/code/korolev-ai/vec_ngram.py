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
