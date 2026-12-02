"""Выделить трёхсловные сочетания и построить частотные векторы окружения."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import math
from pathlib import Path


def adjacent_occurrences(lemmas, _edges):
    for start in range(len(lemmas) - 2):
        end = start + 3
        key = tuple(lemmas[start:end])
        context = lemmas[max(0, start - 2):start] + lemmas[end:end + 2]
        yield (), key, context


def syntactic_occurrences(lemmas, edges):
    neighbors = defaultdict(list)
    for head, label, dependent in edges:
        neighbors[head].append((dependent, label, "исходящая"))
        neighbors[dependent].append((head, label, "входящая"))

    for center, adjacent in neighbors.items():
        for first, second in combinations(sorted(adjacent), 2):
            shape = (first[1:], second[1:])
            members = (center, first[0], second[0])
            words = tuple(lemmas[index] for index in members)
            context = [
                f"{position}:{direction}:{label}:{lemmas[other]}"
                for position, member in enumerate(members, 1)
                for other, label, direction in neighbors[member]
                if other not in members
            ]
            yield shape, words, context


def vectorize(sentences, occurrences, min_count=2, min_score=1.0):
    totals = Counter()
    counts = Counter()
    positions = defaultdict(Counter)
    contexts = defaultdict(Counter)
    for lemmas, edges in sentences:
        for shape, words, context in occurrences(lemmas, edges):
            key = (shape, words)
            totals[shape] += 1
            counts[key] += 1
            positions[shape].update(enumerate(words))
            contexts[key].update(context)

    results = []
    for (shape, words), count in sorted(counts.items()):
        if count < min_count:
            continue
        expected = math.prod(positions[shape][item] for item in enumerate(words))
        score = math.log2(count * totals[shape] ** 2 / expected)
        if score >= min_score:
            results.append({
                "леммы": words,
                "связи": shape,
                "частота": count,
                "мера_сочетаемости": score,
                "контекст": dict(contexts[shape, words]),
            })
    return results


def parsed_sentences(documents, parser, lemmatize, tokenize):
    for document in parser.pipe(documents):
        for sentence in document.sents:
            tokens = [token for token in sentence if tokenize(token.text)]
            indices = {token.i: index for index, token in enumerate(tokens)}
            lemmas = [lemmatize(token.text.lower()) for token in tokens]
            edges = [
                (indices[token.head.i], token.dep_, indices[token.i])
                for token in tokens
                if token.head.i != token.i and token.head.i in indices
            ]
            yield lemmas, edges


def main():
    root = Path(__file__).resolve().parent
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--input", type=Path, default=root / "тексты")
    arguments.add_argument("--output", type=Path, required=True, help="Путь к файлу результата")
    args = arguments.parse_args()
    if not args.input.is_dir():
        arguments.error(f"каталог корпуса не найден: {args.input}")

    import spacy
    from deepseek.common import lemmatize_wordform, read_corpus, save_json, tokenize_wordforms

    documents = read_corpus(str(args.input))
    if not documents:
        arguments.error("в корпусе нет поддерживаемых документов")
    parser = spacy.load("ru_core_news_sm")
    sentences = list(parsed_sentences(documents.values(), parser, lemmatize_wordform, tokenize_wordforms))
    data = {
        "документов": len(documents),
        "смежные": vectorize(sentences, adjacent_occurrences),
        "синтаксические": vectorize(sentences, syntactic_occurrences),
    }
    save_json(data, str(args.output))
    print(f"Смежных: {len(data['смежные'])}, синтаксических: {len(data['синтаксические'])}")


if __name__ == "__main__":
    main()
