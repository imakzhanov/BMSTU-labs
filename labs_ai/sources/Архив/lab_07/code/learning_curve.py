# -*- coding: utf-8 -*-
"""
Оценка числа обучающих примеров MNIST, нужных для точности 0,999.

Для каждого размера выборки N перцептрон обучается до достижения точности TARGET на обучающей
выборке (или до лимита эпох) и проверяется на тестовой выборке MNIST (10 000 примеров).
Кривую обучения "ошибка на тесте от N" аппроксимируем степенным законом err(N) = a * N^(-b) + c
и находим N, при котором err = 1 - TARGET. Если асимптота c >= 1 - TARGET, точность TARGET на тесте
для этой архитектуры недостижима при любом N.

Запуск: python learning_curve.py [--hidden 128] [--seeds 3] [--max-epochs 60] [--lr 0.1]
Результаты: results/learning_curve.csv, results/learning_curve.png
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

import mlp_numpy
from mnist_data import load_mnist

HERE = Path(__file__).resolve().parent
SIZES = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 60000]


def power_law(n, a, b, c):
    return a * n ** (-b) + c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--target", type=float, default=0.999)
    ap.add_argument("--device", default="numpy", choices=["numpy", "auto", "cuda", "mps", "cpu"],
                    help="numpy — как раньше; остальное — PyTorch на выбранном устройстве")
    args = ap.parse_args()
    if args.device == "numpy":
        MLP, train = mlp_numpy.MLP, mlp_numpy.train
    else:
        import mlp_torch
        MLP = lambda hidden, seed: mlp_torch.MLP(hidden, seed, args.device)
        train = mlp_torch.train

    xtr, ytr, xte, yte = load_mnist()
    rows = []
    for n in SIZES:
        tr_acc, te_acc, epochs = [], [], []
        t0 = time.time()
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(xtr))[:n]
            model = MLP(args.hidden, seed)
            e = train(model, xtr[idx], ytr[idx], args.max_epochs, args.lr, rng=rng, stop_acc=args.target)
            if args.device == "numpy":
                tr_acc.append(model.accuracy(xtr[idx], ytr[idx]))
                te_acc.append(model.accuracy(xte, yte))
            else:
                a, b = mlp_torch.to_device(model, xtr[idx], ytr[idx])
                c, d = mlp_torch.to_device(model, xte, yte)
                tr_acc.append(model.accuracy(a, b))
                te_acc.append(model.accuracy(c, d))
            epochs.append(e)
        rows.append((n, float(np.mean(tr_acc)), float(np.mean(te_acc)), float(np.std(te_acc)), float(np.mean(epochs))))
        print(f"N={n:>6}: train={rows[-1][1]:.4f}  test={rows[-1][2]:.4f}±{rows[-1][3]:.4f}  "
              f"эпох={rows[-1][4]:.0f}  ({time.time() - t0:.0f} с)", flush=True)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "learning_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["N", "train_acc", "test_acc", "test_std", "epochs"])
        w.writerows(rows)

    n_arr = np.array([r[0] for r in rows], float)
    err = 1 - np.array([r[2] for r in rows])
    goal = 1 - args.target
    print(f"\nЛучшая точность на тесте: {1 - err.min():.4f} при N={int(n_arr[err.argmin()])}")
    fit = None
    try:
        popt, _ = curve_fit(power_law, n_arr, err, p0=[1.0, 0.5, 0.01],
                            bounds=([0, 0, 0], [np.inf, 3, 0.2]), maxfev=20000)
        fit = popt
        a, b, c = popt
        print(f"Аппроксимация err(N) = {a:.3f} * N^(-{b:.3f}) + {c:.4f}")
        if c < goal:
            n_need = (a / (goal - c)) ** (1 / b)
            print(f"Для точности {args.target} на тесте нужно N ~ {n_need:,.0f} обучающих примеров "
                  f"(экстраполяция; в MNIST их всего 60 000)")
        else:
            print(f"Асимптота ошибки c = {c:.4f} >= {goal:.4f}: точность {args.target} на тесте "
                  f"недостижима для перцептрона с {args.hidden} скрытыми нейронами при любом N "
                  f"(предел ~ {1 - c:.4f})")
    except Exception as e:  # мало точек или расходимость подгонки
        print("Подгонка не удалась:", e)

    full = [r[0] for r in rows if r[1] >= args.target]
    print(f"Точность {args.target} на ОБУЧАЮЩЕЙ выборке достигнута при N = {full}" if full
          else f"Точность {args.target} на обучающей выборке не достигнута ни при одном N за {args.max_epochs} эпох")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogx(n_arr, [r[2] for r in rows], "o-", label="тест")
    ax[0].semilogx(n_arr, [r[1] for r in rows], "s--", label="обучение")
    ax[0].axhline(args.target, color="r", ls=":", label=f"цель {args.target}")
    ax[0].set(xlabel="число обучающих примеров N", ylabel="точность", title="Кривая обучения")
    ax[0].legend()
    ax[1].loglog(n_arr, err, "o-", label="ошибка на тесте")
    if fit is not None:
        grid = np.logspace(np.log10(n_arr.min()), np.log10(n_arr.max() * 10), 100)
        ax[1].loglog(grid, power_law(grid, *fit), "--", label="a*N^-b + c")
    ax[1].axhline(goal, color="r", ls=":", label=f"цель {goal:.3f}")
    ax[1].set(xlabel="N", ylabel="ошибка", title="Ошибка (лог-лог) и экстраполяция")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=130)
    print("Сохранено:", out)


if __name__ == "__main__":
    main()
