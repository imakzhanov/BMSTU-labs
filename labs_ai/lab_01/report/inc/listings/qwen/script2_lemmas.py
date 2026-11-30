"""
Скрипт 2: Векторы документов по леммам (частоты и TF-IDF).
Лемматизация через pymorphy3.
"""
import argparse
import math
from collections import Counter
from typing import Dict

from common import process_documents, save_json


def compute_tf_idf(documents: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    """TF-IDF по леммам. Нулевые веса опускаются."""
    df: Counter = Counter()
    total_docs = len(documents)
    for doc_data in documents.values():
        for term in set(doc_data["lemmas"]):
            df[term] += 1

    tfidf_vectors: Dict[str, Dict[str, float]] = {}
    for doc_key, doc_data in documents.items():
        lemmas = doc_data["lemmas"]
        term_freq = Counter(lemmas)
        total_terms = len(lemmas) or 1
        tfidf: Dict[str, float] = {}
        for term, freq in term_freq.items():
            tf = freq / total_terms
            idf = math.log(total_docs / df[term])
            value = tf * idf
            if value > 0.0:
                tfidf[term] = value
        tfidf_vectors[doc_key] = tfidf
    return tfidf_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Векторы документов по леммам")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    documents = process_documents(args.input)

    freq_vectors: Dict[str, Dict[str, int]] = {}
    for doc_key, doc_data in documents.items():
        freq_vectors[doc_key] = dict(Counter(doc_data["lemmas"]))

    tfidf_vectors = compute_tf_idf(documents)

    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for doc_key in documents.keys():
        result[doc_key] = {
            "freq": freq_vectors[doc_key],
            "tfidf": tfidf_vectors[doc_key],
        }

    save_json(result, f"{args.output}/lemmas_vectors.json")
    print(f"Скрипт 2 готов: {args.output}/lemmas_vectors.json")


if __name__ == "__main__":
    main()
