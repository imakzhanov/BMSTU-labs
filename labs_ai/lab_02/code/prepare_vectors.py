"""Подготовка частотных векторов ЛР2 по итоговой ЛР1 и её корпусу."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from stats_analysis import SECTIONS


HERE = Path(__file__).resolve().parent
LAB01_CODE = HERE.parents[1] / "lab_01" / "code"
FREQUENCIES = {
    "deepseek": ("wordform_vectors", "lemma_vectors", "freq"),
    "qwen": ("wordforms_vectors", "lemmas_vectors", "freq"),
    "gigachat": ("wordform_freq", "lemma_freq", None),
    "korolev-ai": ("vec_wordforms", "vec_lemmas", "counts"),
}


def topic_texts(texts):
    groups = {}
    for name, text in sorted(texts.items()):
        topic, _ = name.split("/", 1)
        groups.setdefault(topic, []).append(text)
    return {f"{topic}/{topic}": "\n".join(parts) for topic, parts in groups.items()}


def deepseek(corpus):
    import spacy
    from common import read_corpus, tokenize_lemmas, lemmatize_wordform

    texts = read_corpus(str(corpus))
    texts.update(topic_texts(texts))
    nlp = spacy.load("ru_core_news_sm")
    for name, parsed in zip(texts, nlp.pipe(texts.values()), strict=True):
        tokens = tokenize_lemmas(texts[name])
        lemmas = {t.i: lemmatize_wordform(t.text.lower())
                  for t in parsed if not t.is_space and not t.is_punct}
        edges = Counter(
            (lemmas[t.head.i], t.dep_, lemmas[t.i]) for t in parsed
            if t.i != t.head.i and t.dep_ and t.dep_ != "ROOT"
            and t.i in lemmas and t.head.i in lemmas
        )
        yield name, Counter(zip(tokens, tokens[1:])), edges


def qwen(corpus):
    from common import lemmatize_tokens, process_documents, tokenize
    from script4_syntax import collect_pair_occurrences, load_nlp

    nlp = load_nlp()
    documents = process_documents(str(corpus))
    combined = topic_texts({name: doc["raw"] for name, doc in documents.items()})
    documents.update({name: {"raw": raw, "lemmas": lemmatize_tokens(tokenize(raw))}
                      for name, raw in combined.items()})
    for name, doc in documents.items():
        tokens = doc["lemmas"]
        counts, _, _, _ = collect_pair_occurrences({name: doc}, nlp)
        edges = {(head, rel, dep): count for (head, dep, rel), count in counts.items()}
        yield name, Counter(zip(tokens, tokens[1:])), edges


def gigachat(corpus):
    from lab_core import read_corpus
    from vec_dep import collect_dep, load_nlp
    from vec_ngram import collect_bigrams, collect_sentences

    nlp = load_nlp()
    texts = read_corpus(corpus)
    texts.update(topic_texts(texts))
    for name, text in texts.items():
        single_doc = {name: text}
        bigrams, _, _, _ = collect_bigrams(collect_sentences(single_doc))
        edges, _, _, _ = collect_dep(single_doc, nlp)
        yield name, bigrams, edges


def korolev(corpus):
    from natasha import Doc, NewsEmbedding, NewsMorphTagger, NewsSyntaxParser, Segmenter
    from utils import get_single_lemma, lemmatize, load_corpus, tokenize

    embedding = NewsEmbedding()
    segmenter = Segmenter()
    tagger = NewsMorphTagger(embedding)
    parser = NewsSyntaxParser(embedding)
    texts = load_corpus(str(corpus))
    texts.update(topic_texts(texts))
    for name, text in texts.items():
        tokens = lemmatize(tokenize(text))
        doc = Doc(text)
        doc.segment(segmenter)
        doc.tag_morph(tagger)
        doc.parse_syntax(parser)
        edges = Counter()
        for sentence in doc.sents:
            lemmas = {t.id: get_single_lemma(t.text) for t in sentence.tokens}
            edges.update((lemmas[t.head_id], t.rel, lemmas[t.id])
                         for t in sentence.tokens if t.head_id in lemmas)
        yield name, Counter(zip(tokens, tokens[1:])), edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=FREQUENCIES)
    parser.add_argument("--lab01", type=Path, default=LAB01_CODE,
                        help="Путь к каталогу code первой лабораторной")
    parser.add_argument("--output", type=Path, default=HERE / "inputs",
                        help="Каталог для входных JSON лабораторной № 2")
    args = parser.parse_args()
    source = args.lab01.resolve() / args.model
    sys.path.insert(0, str(source))
    wordforms, lemmas, field = FREQUENCIES[args.model]
    matrices = {}
    for target, name in zip(SECTIONS[:2], (wordforms, lemmas), strict=True):
        path = source / "results" / f"{name}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        matrices[target] = {key: value[field] if field else value for key, value in raw.items()}

    extract = {"deepseek": deepseek, "qwen": qwen, "gigachat": gigachat, "korolev-ai": korolev}
    matrices["ngrams"] = bigrams = {}
    matrices["dependencies"] = dependencies = {}
    for name, pairs, edges in extract[args.model](source.parent / "тексты"):
        bigrams[name] = {" ".join(pair): n for pair, n in pairs.items()}
        dependencies[name] = {" | ".join(edge): n for edge, n in edges.items()}
    expected = set(matrices["word_forms"])
    topics = {name.split("/", 1)[0] for name in expected}
    combined_keys = {f"{topic}/{topic}" for topic in topics}
    if (not expected or set(matrices["lemmas"]) != expected
            or bigrams.keys() != expected | combined_keys or dependencies.keys() != bigrams.keys()):
        raise ValueError(f"{args.model}: наборы документов или тем в представлениях различаются")

    for section in SECTIONS[:2]:
        # При разделении текстов переводом строки словоформы и леммы не пересекают границу.
        sums = {topic: Counter() for topic in topics}
        for name, vec in matrices[section].items():
            sums[name.split("/", 1)[0]].update(vec)
        matrices[section].update({f"{topic}/{topic}": counts for topic, counts in sums.items()})

    output = args.output / args.model / "results"
    paths = {}
    for name in expected | combined_keys:
        topic, name_in_topic = name.split("/", 1)
        stem = name_in_topic if name in combined_keys else Path(name_in_topic).stem
        path = output / topic / f"{stem}.json"
        if path in paths:
            raise ValueError(f"Несколько объектов используют выходной файл {path}")
        paths[path] = name

    for path, name in sorted(paths.items()):
        result = {}
        for section in SECTIONS:
            vector = matrices[section][name]
            result[section] = {"count": sum(vector.values()), "unique_count": len(vector), "vector": vector}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print(f"{args.model}: {len(expected)} документов, {len(topics)} кластеров")


if __name__ == "__main__":
    main()
