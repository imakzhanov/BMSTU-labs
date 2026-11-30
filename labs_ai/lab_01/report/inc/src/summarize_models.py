"""Produce report table rows from saved Lab 1 JSON outputs."""

import itertools
import json
from pathlib import Path


INC = Path(__file__).resolve().parents[1]
DATA = INC / "data"
MODELS = {
    "deepseek": ("DeepSeek", "stage_2_fix"),
    "qwen": ("Qwen", "stage_2_fix"),
    "gigachat": ("GigaChat", "stage_2_odt"),
    "korolev": ("Королёв-ИИ", "stage_2_followup"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_vectors(model):
    directory = DATA / model / MODELS[model][1] / "corpus"

    def get(filename):
        return read(directory / filename)

    if model == "deepseek":
        docs = [get("wordform_vectors.json"), get("lemma_vectors.json")]
        ngram = get("ngram_context_vectors.json")
        syntax = get("syntax_context_vectors.json")
        bigrams, pairs = ngram["bigram_vectors"], syntax["pair_vectors"]
        return docs, ngram["word_vectors"], syntax["word_vectors"], [
            key.split(" ", 1) for key in bigrams
        ], [key.split(" || ") for key in pairs], "freq"
    if model == "qwen":
        docs = [get("wordforms_vectors.json"), get("lemmas_vectors.json")]
        ngram, syntax = get("ngrams_vectors.json"), get("syntax_vectors.json")
        bigrams = [key.split("_", 1) for key in ngram if "_" in key]
        pairs = []
        for key in syntax:
            if "|" in key and "->" in key:
                pair, label = key.rsplit("|", 1)
                head, dependent = pair.split("->", 1)
                pairs.append((head, label, dependent))
        return docs, [key for key in ngram if "_" not in key], [
            key for key in syntax if "|" not in key
        ], bigrams, pairs, "freq"
    if model == "gigachat":
        docs = [get("wordform_freq.json"), get("lemma_freq.json")]
        return docs, get("ngram_word_ctx.json"), get("dep_word_ctx.json"), [
            key.split("_", 1) for key in get("ngram_bigram_ctx.json")
        ], [key.split("_", 2) for key in get("dep_pair_ctx.json")], None
    docs = [get("vec_wordforms.json"), get("vec_lemmas.json")]
    ngram, syntax = get("vec_ngram.json"), get("vec_syntax.json")
    return docs, ngram["words"], syntax["words"], [
        key.split("_", 1) for key in ngram["phrases"]
    ], [key.split("-->", 2) for key in syntax["phrases"]], "counts"


def dimensions(documents, frequency_key):
    return len({term for vector in documents.values()
                for term in (vector[frequency_key] if frequency_key else vector)})


def word_pairs(pairs):
    return {tuple(sorted((parts[0], parts[-1]))) for parts in pairs
            if all(term.replace("-", "").isalpha() for term in (parts[0], parts[-1]))}


def cells(*values):
    return " & ".join(str(value) for value in values) + r" \\"


def decimal(value, precision=2):
    return f"{value:.{precision}f}".replace(".", "{,}")


def main():
    rows = []
    comparable = {}
    for model, (label, _) in MODELS.items():
        documents, ngram, syntax, bigrams, pairs, key = load_vectors(model)
        assert len(documents[0]) == len(documents[1]) == 50
        rows.append(cells(label, *(dimensions(data, key) for data in documents),
                          len(ngram), len(bigrams), len(syntax), len(pairs)))
        comparable[model] = (word_pairs(bigrams), word_pairs(pairs))

    def macro(name, lines):
        return "\\newcommand{\\" + name + "}{%\n" + "\n".join(lines) + "\n}\n"

    results = macro("VectorRows", rows)
    rows = []
    for first, second in itertools.combinations(MODELS, 2):
        similarity = [len(a & b) / len(a | b)
                      for a, b in zip(comparable[first], comparable[second])]
        rows.append(cells(MODELS[first][0], MODELS[second][0],
                          *(decimal(value, 3) for value in similarity)))
    results += macro("SimilarityRows", rows)

    measurements = read(DATA / "benchmark_models.json")["runs"]
    by_size = {(run["documents"], run["model"]): run["steps"] for run in measurements}
    assert len(by_size) == 12
    sizes = sorted({size for size, _ in by_size})
    times = {(size, model): sum(step["seconds"] for step in steps)
             for (size, model), steps in by_size.items()}
    results += macro("TimeRows", [cells(size, *(decimal(times[size, model]) for model in MODELS))
                                  for size in sizes])
    results += macro("PerformanceRows", [
        cells(MODELS[model][0], decimal(times[50, model]),
              decimal(max(step["peak_working_set_mib"] for step in by_size[50, model]), 1))
        for model in MODELS
    ])
    for index, model in enumerate(MODELS):
        coordinates = " ".join(f"({size},{times[size, model]:.3f})" for size in sizes)
        results += macro(f"TimeSeries{chr(65 + index)}", [coordinates])
    results += macro("MeasurementRows", [
        cells(label, r"\texttt{" + step["script"].replace("_", r"\_") + "}",
              decimal(step["seconds"]),
              decimal(step["peak_working_set_mib"], 1))
        for model, (label, _) in MODELS.items() for step in by_size[50, model]
    ])
    (INC / "results.tex").write_text(results, encoding="utf-8")


if __name__ == "__main__":
    main()
