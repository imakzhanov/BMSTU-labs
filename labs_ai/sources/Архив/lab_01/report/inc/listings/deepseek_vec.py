def tokenize_words(text: str) -> list[str]:
    """Словоформы: русские слова в нижнем регистре, с дефисом внутри."""
    return [normalize_token(m.group(0)) for m in WORD_RE.finditer(text)]

def vector_ngrams(lemmas: list[str],
                  min_count: int = 2,
                  min_pmi: float = 1.0) -> Counter:
    """Униграммы + биграммы/триграммы с фильтром по частоте и PMI (log2)."""
    n = len(lemmas)
    result: Counter = Counter()

    uni = Counter(lemmas)
    for w, c in uni.items():
        result[w] += c

    if n < 2:
        return result

    bigrams_all = Counter(zip(lemmas, lemmas[1:]))
    trigrams_all = Counter(zip(lemmas, lemmas[1:], lemmas[2:]))

    total_bigrams = sum(bigrams_all.values())
    total_trigrams = sum(trigrams_all.values())

    if total_bigrams > 0:
        for (w1, w2), c in bigrams_all.items():
            if c < min_count:
                continue
            p_w1 = uni[w1] / n
            p_w2 = uni[w2] / n
            p_pair = c / total_bigrams
            if p_w1 <= 0 or p_w2 <= 0 or p_pair <= 0:
                continue
            pmi = math.log2(p_pair / (p_w1 * p_w2))
            if pmi >= min_pmi:
                result[f"{w1} {w2}"] += c

    if total_trigrams > 0:
        for (w1, w2, w3), c in trigrams_all.items():
            if c < min_count:
                continue
            p_tri = c / total_trigrams
            p_w1 = uni[w1] / n
            p_w2 = uni[w2] / n
            p_w3 = uni[w3] / n
            if p_w1 <= 0 or p_w2 <= 0 or p_w3 <= 0 or p_tri <= 0:
                continue
            pmi = math.log2(p_tri / (p_w1 * p_w2 * p_w3))
            if pmi >= min_pmi:
                result[f"{w1} {w2} {w3}"] += c

    return result

def vector_dependencies(text: str) -> Counter:
    """Пары "голова -> зависимое", слова приводятся к леммам pymorphy3."""
    result: Counter = Counter()
    for doc in NLP.pipe(_split_for_spacy(text)):
        for token in doc:
            if token.is_punct or token.is_space or token.like_num:
                continue
            if token.dep_ == "ROOT":
                continue
            head = token.head
            if head.is_punct or head.is_space or head.like_num:
                continue
            if head.dep_ == "ROOT" and head == token:
                continue

            dep_word = token.text
            head_word = head.text
            if not WORD_RE.fullmatch(dep_word):
                continue
            if not WORD_RE.fullmatch(head_word):
                continue

            dep_lemma = lemma_of(normalize_token(dep_word))
            head_lemma = lemma_of(normalize_token(head_word))
            key = f"{head_lemma} -> {dep_lemma}"
            result[key] += 1
    return result