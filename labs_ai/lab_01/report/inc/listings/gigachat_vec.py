def build_dep_vectors_and_collocations(texts: Dict[str, str]) -> Dict:
    """
    Строит векторы слов и коллокации на основе синтаксических зависимостей (spaCy).

    Возвращает:
    {
      "vectors": {"лемма_губернатора": {"тип_связи:лемма_зависимого": частота, ...}, ...},
      "collocations": [{"phrase": "лемма_губернатора лемма_зависимого", "freq": N, "score": PPMI}, ...]
    }
    """
    gov_counts = Counter()          # слово как губернатор (по числу связей)
    dep_counts = Counter()          # слово как зависимое (по числу связей)
    pair_counts = Counter()         # (губернатор, зависимое) -> число связей
    cooccurrence = defaultdict(lambda: defaultdict(int))   # матрица смежности графа

    total_links = 0                 # всего учтённых синтаксических связей

    document_vectors = {}
    for name, content in tqdm(texts.items(), desc="Разбор зависимостей", leave=False):
        doc_counts = document_vectors[name] = Counter()
        doc = nlp(content)
        lemmas = [_lemma_or_none(token.text) for token in doc]

        for token in doc:
            dep_lemma = lemmas[token.i]
            if dep_lemma is None:
                continue

            # Пропускаем корень предложения, чтобы не создавать фиктивные связи
            if token.dep_ == "ROOT":
                continue

            gov_lemma = lemmas[token.head.i]
            # Защита от ошибок разметки, служебных слов и совпадения лемм
            if gov_lemma is None or gov_lemma == dep_lemma:
                continue

            relation = token.dep_
            gov_counts[gov_lemma] += 1
            dep_counts[dep_lemma] += 1
            pair_counts[(gov_lemma, dep_lemma)] += 1
            doc_counts[f"{gov_lemma} --{relation}--> {dep_lemma}"] += 1
            cooccurrence[gov_lemma][f"{relation}:{dep_lemma}"] += 1
            total_links += 1
