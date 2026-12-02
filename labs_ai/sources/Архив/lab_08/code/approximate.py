"""ЛР8, вариант 12: аппроксимация функций алгоритмами ABC и GA из MEALPY.

Запуск из корня: .venv/bin/python lab_08/code/approximate.py
Интервал g в задании отсутствует: по умолчанию принят интервал f.
Модель — полином Чебышева на нормированном интервале [-1, 1].
"""

import argparse
import csv
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.chebyshev import chebvander


class BudgetReached(Exception):
    """Остановка непосредственно перед превышением бюджета вычислений MSE."""


class Objective:
    def __init__(self, matrix, target, budget):
        self.matrix = matrix
        self.target = target
        self.budget = budget
        self.calls = 0
        self.best_loss = float("inf")
        self.best = None
        self.history = []

    def __call__(self, coefficients):
        if self.calls >= self.budget:
            raise BudgetReached
        residual = self.matrix @ coefficients - self.target
        loss = float(np.mean(residual**2))
        if not np.isfinite(loss):
            raise ValueError("Получено нечисловое значение MSE")
        self.calls += 1
        if loss < self.best_loss:
            self.best_loss = loss
            self.best = np.array(coefficients, copy=True)
        self.history.append(self.best_loss)
        return loss


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(predicted, target):
    error = predicted - target
    mse = float(np.mean(error**2))
    return {"mse": mse, "rmse": float(np.sqrt(mse)),
            "max_error": float(np.max(np.abs(error)))}


def optimize(name, matrix, target, initial, seed, args):
    from mealpy import FloatVar
    from mealpy.evolutionary_based import GA
    from mealpy.swarm_based import ABC

    objective = Objective(matrix, target, args.budget)
    dimensions = matrix.shape[1]
    problem = {
        "bounds": FloatVar(lb=[-args.bound] * dimensions,
                           ub=[args.bound] * dimensions),
        "minmax": "min", "obj_func": objective, "log_to": None,
    }
    # Достаточный предел эпох. Оба метода останавливает общий счетчик MSE.
    if name == "ABC":
        model = ABC.OriginalABC(epoch=args.budget, pop_size=args.population,
                                n_limits=args.limit)
    else:
        model = GA.BaseGA(epoch=args.budget, pop_size=args.population,
                          pc=0.9, pm=0.1, selection="tournament", k_way=0.2,
                          crossover="arithmetic", mutation="flip",
                          mutation_multipoints=True)
    start = time.perf_counter()
    try:
        model.solve(problem, mode="single", seed=seed,
                    starting_solutions=initial.copy())
    except BudgetReached:
        pass
    elapsed = time.perf_counter() - start
    if objective.calls != args.budget or objective.best is None:
        raise RuntimeError("Алгоритм завершился раньше заданного бюджета")
    return objective, elapsed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=20000,
                        help="число вычислений MSE на один запуск")
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--degree-f", type=int, default=12)
    parser.add_argument("--degree-g", type=int, default=2)
    parser.add_argument("--train-size", type=int, default=201)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--g-min", type=float, default=-2 * np.pi)
    parser.add_argument("--g-max", type=float, default=2 * np.pi)
    parser.add_argument("--bound", type=float, default=2.0,
                        help="границы коэффициентов нормированной модели")
    parser.add_argument("--limit", type=int, default=50,
                        help="предел неудачных попыток ABC")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if not 6 <= args.population <= 10000 or args.population % 2:
        parser.error("population должна быть четной, от 6 до 10000")
    if not args.population + 2 <= args.budget <= 100000:
        parser.error("budget должна быть больше population + 1 и не выше 100000")
    if args.repeats < 2 or args.seed < 0:
        parser.error("repeats >= 2, seed >= 0")
    if args.test_size < 2 or args.train_size < 3:
        parser.error("недостаточный размер сетки")
    if min(args.degree_f, args.degree_g) < 1:
        parser.error("степени должны быть положительными")
    if max(args.degree_f, args.degree_g) >= args.train_size:
        parser.error("степень должна быть меньше train-size")
    if not np.isfinite([args.g_min, args.g_max, args.bound]).all():
        parser.error("границы должны быть конечными числами")
    if args.g_min >= args.g_max or args.bound <= 0 or not 1 <= args.limit <= 1000:
        parser.error("некорректный интервал, bound или limit")
    # Узлы тестовой сетки лежат строго между обучающими узлами.
    if args.test_size % (args.train_size - 1):
        parser.error("test-size должна быть кратна train-size - 1")
    return args


def main():
    args = parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    runs, baselines, summaries = [], [], []
    functions = [
        ("f", lambda x: np.sin(x) * (np.sin(x) + np.cos(x)),
         -2 * np.pi, 2 * np.pi, args.degree_f),
        ("g", lambda x: x**2 + x - 5, args.g_min, args.g_max, args.degree_g),
    ]
    metadata = vars(args).copy()
    metadata["output"] = str(output)
    metadata.update(platform=platform.platform(), machine=platform.machine(),
                    python=platform.python_version(),
                    packages={name: version(name) for name in ("mealpy", "numpy", "matplotlib")})
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for label, function, left, right, degree in functions:
        train_t = np.linspace(-1, 1, args.train_size)
        test_t = -1 + 2 * (np.arange(args.test_size) + 0.5) / args.test_size
        train_x = left + (train_t + 1) * (right - left) / 2
        test_x = left + (test_t + 1) * (right - left) / 2
        train_y, test_y = function(train_x), function(test_x)
        scale = max(float(np.max(np.abs(train_y))), 1.0)
        train_matrix = chebvander(train_t, degree)
        test_matrix = chebvander(test_t, degree)
        reference = np.linalg.lstsq(train_matrix, train_y / scale, rcond=None)[0]
        baselines.append({"function": label, "degree": degree,
                          "within_bounds": bool(np.all(np.abs(reference) <= args.bound)),
                          **metrics(test_matrix @ reference * scale, test_y)})
        fig, (fit_ax, curve_ax) = plt.subplots(1, 2, figsize=(12, 4))
        fit_ax.plot(test_x, test_y, color="black", label="Исходная функция")
        fit_ax.plot(test_x, test_matrix @ reference * scale, ":", label="МНК")
        for algorithm in ("ABC", "GA"):
            histories, best_row, best_prediction = [], None, None
            for repeat in range(args.repeats):
                seed = args.seed + repeat
                initial = np.random.default_rng(seed).uniform(
                    -args.bound, args.bound, (args.population, degree + 1))
                objective, elapsed = optimize(algorithm, train_matrix, train_y / scale,
                                               initial, seed, args)
                predicted = test_matrix @ objective.best * scale
                row = {"function": label, "algorithm": algorithm, "seed": seed,
                       "degree": degree, "left": left, "right": right,
                       "evaluations": objective.calls, "seconds": elapsed,
                       "train_mse": objective.best_loss * scale**2,
                       **metrics(predicted, test_y),
                       "chebyshev_coefficients": json.dumps((objective.best * scale).tolist())}
                runs.append(row)
                histories.append(np.array(objective.history) * scale**2)
                # Представительный график выбирается по обучающей ошибке.
                if best_row is None or row["train_mse"] < best_row["train_mse"]:
                    best_row, best_prediction = row, predicted
                write_csv(output / "runs.csv", runs)
                print(f"{label} {algorithm} seed={seed}: MSE={row['mse']:.6g}, "
                      f"RMSE={row['rmse']:.6g}, {elapsed:.2f} с", flush=True)
            selected = [r for r in runs if r["function"] == label and r["algorithm"] == algorithm]
            summary = {"function": label, "algorithm": algorithm, "repeats": args.repeats}
            for field in ("mse", "rmse", "max_error", "seconds"):
                values = [r[field] for r in selected]
                summary[field + "_mean"] = float(np.mean(values))
                summary[field + "_std"] = float(np.std(values, ddof=1))
            summaries.append(summary)
            fit_ax.plot(test_x, best_prediction, "--", label=f"{algorithm}, seed={best_row['seed']}")
            checkpoints = np.unique(np.linspace(0, args.budget - 1, min(300, args.budget)).astype(int))
            curves = np.array(histories)[:, checkpoints]
            curve_ax.plot(checkpoints + 1, np.median(curves, axis=0), label=algorithm)
            curve_ax.fill_between(checkpoints + 1, np.quantile(curves, 0.25, axis=0),
                                  np.quantile(curves, 0.75, axis=0), alpha=0.15)
            write_csv(output / f"convergence_{label}_{algorithm}.csv", [
                {"evaluations": int(index + 1),
                 **{f"seed_{args.seed + j}": float(histories[j][index]) for j in range(args.repeats)}}
                for index in checkpoints])
        fit_ax.set(xlabel="x", ylabel=label + "(x)", title=f"Полином степени {degree}")
        curve_ax.set(xlabel="Вычисления MSE", ylabel="Лучшая обучающая MSE",
                     yscale="log", title="Медиана и межквартильный диапазон")
        for axis in (fit_ax, curve_ax):
            axis.grid(alpha=0.25)
            axis.legend()
        fig.tight_layout()
        fig.savefig(output / f"approximation_{label}.png", dpi=180)
        plt.close(fig)
        write_csv(output / "summary.csv", summaries)
        write_csv(output / "least_squares.csv", baselines)
    print(f"Результаты сохранены в {output.resolve()}")


if __name__ == "__main__":
    main()
