# src/wordform_vectors.py
import argparse
from collections import Counter

from common import read_corpus, tokenize_wordforms, sparse_vector_from_counts, save_json


def build_idf(docs_tokens):
    n = len(docs_tokens)
    df = Counter()
    for tokens in docs_tokens.values():
        df.update(set(tokens))
    return {term: (n / df[term]) for term in df}  # простой IDF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    docs = read_corpus(args.input)
    docs_tokens = {key: tokenize_wordforms(text) for key, text in docs.items()}

    idf = build_idf(docs_tokens)

    result = {}
    for key, tokens in docs_tokens.items():
        cnt = Counter(tokens)
        result[key] = {
            "freq": sparse_vector_from_counts(cnt),
            "tfidf": sparse_vector_from_counts(cnt, idf),
        }

    out_path = f"{args.output}/wordform_vectors.json"
    save_json(result, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
