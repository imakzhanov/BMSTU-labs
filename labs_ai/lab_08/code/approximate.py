"""Аппроксимация двух функций методом серых волков и генетическим алгоритмом."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from numpy.polynomial.chebyshev import chebvander

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BOUND = 2.0
POPULATION = 40
GENERATIONS = 499
REPEATS = 5


def grey_wolves(population, losses, rng, step):
    leaders = population[np.argsort(losses, kind="stable")[:3], None, :]
    a = 2 * (1 - step)
    r1 = rng.random((3, *population.shape))
    r2 = rng.random((3, *population.shape))
    distances = np.abs(2 * r2 * leaders - population)
    return np.mean(leaders - (2 * a * r1 - a) * distances, axis=0)


def genetic(population, losses, rng, step):
    n = len(population)
    candidates = rng.integers(n, size=(2, n, 3))
    winning = np.take_along_axis(candidates, losses[candidates].argmin(axis=2, keepdims=True), axis=2)
    first, second = population[winning[:, :, 0]]
    blend = rng.uniform(-0.15, 1.15, size=(n, 1))
    children = blend * first + (1 - blend) * second
    change = rng.random(children.shape) < 0.1
    children += change * rng.normal(0, 0.2 * (1 - step) + 0.002, size=children.shape)
    # Сохранить лучший вектор в первом элементе нового поколения.
    children[0] = population[losses.argmin()]
    return children


def optimize(method, matrix, target, initial, seed):
    rng = np.random.default_rng(seed)
    population = initial.copy()
    best_loss = np.inf
    history = []
    start = perf_counter()
    for generation in range(GENERATIONS + 1):
        losses = np.mean((matrix @ population.T - target[:, None]) ** 2, axis=0)
        i = losses.argmin()
        if losses[i] < best_loss:
            best_loss = float(losses[i])
            best = population[i].copy()
        history.append(best_loss)
        if generation < GENERATIONS:
            step = generation / max(1, GENERATIONS - 1)
            population = np.clip(method(population, losses, rng, step), -BOUND, BOUND)
    return best, np.array(history), perf_counter() - start


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def errors(matrix, coef, target):
    residual = matrix @ coef - target
    mse = float(np.mean(residual ** 2))
    return dict(mse=mse, rmse=float(np.sqrt(mse)), max_error=float(np.max(np.abs(residual))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--g-min", type=float, default=-2 * np.pi)
    parser.add_argument("--g-max", type=float, default=2 * np.pi)
    args = parser.parse_args()
    if not np.isfinite([args.g_min, args.g_max]).all() or args.g_min >= args.g_max:
        parser.error("границы интервала g должны быть конечными и возрастающими")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    train_t = np.linspace(-1, 1, 201)
    test_t = -1 + 2 * (np.arange(1000) + 0.5) / 1000
    functions = (
        ("f", lambda x: np.sin(x) * (np.sin(x) + np.cos(x)), -2 * np.pi, 2 * np.pi, 12),
        ("g", lambda x: x * x + x - 5, args.g_min, args.g_max, 2),
    )
    rows, summaries, references = [], [], []
    for name, func, left, right, degree in functions:
        x_train = left + (train_t + 1) * (right - left) / 2
        x_test = left + (test_t + 1) * (right - left) / 2
        y_train, y_test = func(x_train), func(x_test)
        scale = np.max(np.abs(y_train))
        a = chebvander(train_t, degree)
        test = chebvander(test_t, degree)
        reference = np.linalg.lstsq(a, y_train, rcond=None)[0]
        references.append(dict(function=name, degree=degree, **errors(test, reference, y_test)))
        fig, (fit, curve) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        fit.plot(x_test, y_test, color="black", label="Исходная функция")
        fit.plot(x_test, test @ reference, ":", label="Наименьшие квадраты")
        for label, method in (("GWO", grey_wolves), ("GA", genetic)):
            records = []
            histories = []
            for seed in range(REPEATS):
                initial = np.random.default_rng(seed).uniform(-BOUND, BOUND, (POPULATION, degree + 1))
                coef, history, seconds = optimize(method, a, y_train / scale, initial, seed)
                coef *= scale
                history *= scale ** 2
                row = dict(function=name, algorithm=label, seed=seed, degree=degree,
                           evaluations=len(history) * POPULATION, seconds=seconds,
                           train_mse=history[-1], **errors(test, coef, y_test),
                           coefficients=json.dumps(coef.tolist()))
                rows.append(row)
                records.append((row, coef))
                histories.append(history)
            best, coef = min(records, key=lambda record: record[0]["train_mse"])
            fit.plot(x_test, test @ coef, "--", label=f"{label}, запуск {best['seed']}")
            counts = POPULATION * np.arange(1, len(histories[0]) + 1)
            lo, med, hi = np.quantile(histories, [0.25, 0.5, 0.75], axis=0)
            curve.plot(counts, med, label=label)
            curve.fill_between(counts, lo, hi, alpha=0.15)
            write_rows(output / f"convergence_{name}_{label}.csv", [
                dict(evaluations=int(n), p25=q1, median=q2, p75=q3)
                for n, q1, q2, q3 in zip(counts, lo, med, hi, strict=True)
            ])
            summary = dict(function=name, algorithm=label)
            for field in ("mse", "rmse", "max_error", "seconds"):
                observations = [row[field] for row, _ in records]
                summary[f"{field}_mean"] = np.mean(observations)
                summary[f"{field}_std"] = np.std(observations, ddof=1)
            summaries.append(summary)
        fit.set(xlabel="Аргумент", ylabel="Значение функции")
        curve.set(xlabel="Число вычислений функции ошибки", ylabel="Лучшая ошибка обучения", yscale="log")
        for axis in (fit, curve):
            axis.legend()
            axis.grid(alpha=0.3)
        fig.savefig(output / f"approximation_{name}.png", dpi=200)
        plt.close(fig)
    write_rows(output / "runs.csv", rows)
    write_rows(output / "summary.csv", summaries)
    write_rows(output / "least_squares.csv", references)
    config = dict(g_min=args.g_min, g_max=args.g_max, repeats=REPEATS,
                  population=POPULATION, budget=POPULATION * (GENERATIONS + 1))
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Результаты: {output.resolve()}")


if __name__ == "__main__":
    main()
