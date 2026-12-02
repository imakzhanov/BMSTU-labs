def tokenize_words(text):
    return re.findall(r'\b[а-яё]+(?:-[а-яё]+)*\b', text.lower())

def build_vectors(self, text_data):
    words = tokenize_words(text_data)
    wf_vec = Counter(words)

    lemmas = [self.get_lemma(w) for w in words]
    lem_vec = Counter(lemmas)

    ng_vec = Counter(lemmas)
    total_tokens = len(lemmas)

    if total_tokens > 0:
        for n in [2, 3]:
            candidates = []
            for i in range(len(lemmas) - n + 1):
                candidates.append(tuple(lemmas[i:i+n]))

            cand_counts = Counter(candidates)
            for ngram, count in cand_counts.items():
                if count >= 2:
                    p_ngram = count / total_tokens
                    p_prod = 1.0
                    for word in ngram:
                        p_prod *= (lem_vec[word] / total_tokens)

                    pmi = math.log2(p_ngram / p_prod) if p_prod > 0 else 0
                    if pmi >= 1.0:
                        ng_vec[" ".join(ngram)] = count

    dep_vec = Counter()
    doc = self.nlp(text_data)
    for token in doc:
        if token.dep_ == 'ROOT' or token.pos_ in ('PUNCT', 'NUM', 'SPACE') or not token.text.strip():
            continue

        head = token.head
        if head.pos_ not in ('PUNCT', 'NUM', 'SPACE'):
            h_lemma = self.get_lemma(head.text.lower())
            t_lemma = self.get_lemma(token.text.lower())
            dep_vec[f"{h_lemma} -> {t_lemma}"] += 1

    return {
        "word_forms": self._format_vec(wf_vec),
        "lemmas": self._format_vec(lem_vec),
        "ngrams": self._format_vec(ng_vec),
        "dependencies": self._format_vec(dep_vec)
    }