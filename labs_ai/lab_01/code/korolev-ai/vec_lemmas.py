import argparse
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from utils import load_corpus, tokenize, lemmatize, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    corpus_dict = load_corpus(args.input)
    paths = list(corpus_dict.keys())
    texts = [" ".join(lemmatize(tokenize(doc))) for doc in corpus_dict.values()]

    cv = CountVectorizer()
    tfidf = TfidfVectorizer()
    counts = cv.fit_transform(texts)
    tfidf_matrix = tfidf.fit_transform(texts)
    vocab = cv.get_feature_names_out()
    results = {}

    for i, path in enumerate(paths):
        count_vec = {vocab[idx]: float(val) for idx, val in zip(counts[i].indices, counts[i].data)}
        tfidf_vec = {vocab[idx]: float(val) for idx, val in zip(tfidf_matrix[i].indices, tfidf_matrix[i].data)}
        results[path] = {"counts": count_vec, "tfidf": tfidf_vec}

    save_json(results, f"{args.output}/vec_lemmas.json")

if __name__ == "__main__":
    main()
