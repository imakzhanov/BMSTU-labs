def build(texts):
    word_contexts = defaultdict(Counter)   # lemma -> Counter(соседних лемм)
    unigram_counts = Counter()
    bigram_counts = Counter()

    document_vectors = {}
    for name, text in texts.items():
        lemmas = lemmas_of(text)
        document_vectors[name] = dict(Counter(f"{left} {right}" for left, right in zip(lemmas, lemmas[1:])))
        unigram_counts.update(lemmas)

        for i, w in enumerate(lemmas):
            lo = max(0, i - WINDOW)
            hi = min(len(lemmas), i + WINDOW + 1)
            for j in range(lo, hi):
                if i != j:
                    word_contexts[w][lemmas[j]] += 1

        for i in range(len(lemmas) - 1):
            bigram_counts[(lemmas[i], lemmas[i + 1])] += 1
