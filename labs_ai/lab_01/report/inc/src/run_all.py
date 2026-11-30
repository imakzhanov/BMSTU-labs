"""Запустить все четыре реализации векторизации на одном корпусе."""

import subprocess
import sys
import argparse
from pathlib import Path


PIPELINES = {
    "deepseek": ("wordform_vectors.py", "lemma_vectors.py",
                 "ngram_context_vectors.py", "syntax_context_vectors.py"),
    "qwen": ("script1_wordforms.py", "script2_lemmas.py",
             "script3_ngrams.py", "script4_syntax.py"),
    "gigachat": ("vec_wordform.py", "vec_lemma.py", "vec_ngram.py", "vec_dep.py"),
    "korolev-ai": ("vec_wordforms.py", "vec_lemmas.py", "vec_ngram.py", "vec_syntax.py"),
}


def main():
    code = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=code / "тексты")
    parser.add_argument("--output", type=Path, help="Общий каталог для результатов моделей")
    parser.add_argument("--model", choices=PIPELINES, nargs="+", default=list(PIPELINES))
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"каталог корпуса не найден: {args.input}")
    for model in args.model:
        print(f"\n=== {model} ===", flush=True)
        directory = code / model
        output = directory / "results" if args.output is None else args.output.resolve() / model
        for name in PIPELINES[model]:
            subprocess.run(
                [sys.executable, str(directory / name), "--input", str(args.input.resolve()),
                 "--output", str(output)],
                check=True,
            )


if __name__ == "__main__":
    main()
