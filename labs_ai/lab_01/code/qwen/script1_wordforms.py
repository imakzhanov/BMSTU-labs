"""
Скрипт 1: Векторы документов по словоформам (частоты и TF-IDF).
Словоформы приводятся к нижнему регистру, грамматическая форма сохраняется.
"""
import argparse
import math
from collections import Counter
from typing import Dict

from common import process_documents, save_json


def compute_tf_idf(documents: Dict[str, Dict]) -> Dict[str, Dict[str, float]]:
    """TF-IDF по словоформам. Координаты с нулевым весом опускаются."""
    df: Counter = Counter()
    total_docs = len(documents)

    for doc_data in documents.values():
        for term in set(doc_data["tokens"]):
            df[term] += 1

    tfidf_vectors: Dict[str, Dict[str, float]] = {}
    for doc_key, doc_data in documents.items():
        tokens = doc_data["tokens"]
        term_freq = Counter(tokens)
        total_terms = len(tokens) or 1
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
    parser = argparse.ArgumentParser(description="Векторы документов по словоформам")
    parser.add_argument("--input", required=True, help="Папка с .txt файлами")
    parser.add_argument("--output", required=True, help="Папка для результата")
    args = parser.parse_args()

    documents = process_documents(args.input)
    # Приведение словоформ к нижнему регистру
    for doc_data in documents.values():
        doc_data["tokens"] = [t.lower() for t in doc_data["tokens"]]

    freq_vectors: Dict[str, Dict[str, int]] = {}
    for doc_key, doc_data in documents.items():
        freq_vectors[doc_key] = dict(Counter(doc_data["tokens"]))

    tfidf_vectors = compute_tf_idf(documents)

    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for doc_key in documents.keys():
        result[doc_key] = {
            "freq": freq_vectors[doc_key],
            "tfidf": tfidf_vectors[doc_key],
        }

    save_json(result, f"{args.output}/wordforms_vectors.json")
    print(f"Скрипт 1 готов: {args.output}/wordforms_vectors.json")


if __name__ == "__main__":
    main()
