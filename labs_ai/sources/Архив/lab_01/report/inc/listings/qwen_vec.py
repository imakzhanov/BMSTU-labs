def is_valid_dep_token(t):
    """Проверка токена для синтаксических зависимостей (без проверки на ROOT)."""
    return (t.pos_ not in ('PUNCT', 'NUM', 'SYM', 'X', 'SPACE') and 
            not t.is_space)

def build_vectors(text: str):
    """Строит 4 типа векторов для переданного текста."""
    # 1. word_forms
    raw_words = WORD_REGEX.findall(text.lower())
    word_forms = defaultdict(int)
    for w in raw_words:
        word_forms[w] += 1

    # 2. lemmas
    lemmas_list = [morph.parse(w)[0].normal_form for w in raw_words]
    lemmas = defaultdict(int)
    for l in lemmas_list:
        lemmas[l] += 1

    # 3. ngrams
    unigram_counts = defaultdict(int)
    bigram_counts = defaultdict(int)
    trigram_counts = defaultdict(int)

    n_total = len(lemmas_list)

    for i in range(n_total):
        unigram_counts[lemmas_list[i]] += 1
        if i < n_total - 1:
            bigram = (lemmas_list[i], lemmas_list[i+1])
            bigram_counts[bigram] += 1
        if i < n_total - 2:
            trigram = (lemmas_list[i], lemmas_list[i+1], lemmas_list[i+2])
            trigram_counts[trigram] += 1

    ngrams = defaultdict(int)
    # Униграммы добавляем всегда
    for w, c in unigram_counts.items():
        ngrams[w] = c

    # Биграммы с фильтром
    for bg, c in bigram_counts.items():
        if c >= 2:
            pmi = math.log2((c * n_total) / (unigram_counts[bg[0]] * unigram_counts[bg[1]]))
            if pmi >= 1.0:
                ngrams[f"{bg[0]} {bg[1]}"] = c

    # Триграммы с фильтром
    for tg, c in trigram_counts.items():
        if c >= 2:
            pmi = math.log2((c * (n_total ** 2)) / (unigram_counts[tg[0]] * unigram_counts[tg[1]] * unigram_counts[tg[2]]))
            if pmi >= 1.0:
                ngrams[f"{tg[0]} {tg[1]} {tg[2]}"] = c

    # 4. dependencies
    dependencies = defaultdict(int)
    doc = nlp(text)
    for token in doc:
        # Исключаем только сам токен-корень
        if token.dep_ == 'ROOT' or token.head == token:
            continue
        if not is_valid_dep_token(token):
            continue

        head = token.head
        # Главное слово-корень оставляем, но проверяем его часть речи
        if not is_valid_dep_token(head):
            continue

        head_lemma = morph.parse(head.text)[0].normal_form
        dep_lemma = morph.parse(token.text)[0].normal_form

        key = f"{head_lemma} -> {dep_lemma}"
        dependencies[key] += 1

    # Формирование итогового словаря
    def format_vector(vec_dict):
        count = sum(vec_dict.values())
        return {
            "count": count,
            "unique_count": len(vec_dict),
            "vector": dict(vec_dict)
        }

    return {
        "word_forms": format_vector(word_forms),
        "lemmas": format_vector(lemmas),
        "ngrams": format_vector(ngrams),
        "dependencies": format_vector(dependencies)
    }