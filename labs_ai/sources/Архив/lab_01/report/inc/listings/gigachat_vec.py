def _tokenize(self, text: str) -> List[str]:
    return [match.group(0).lower() for match in self.token_re.finditer(text)]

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