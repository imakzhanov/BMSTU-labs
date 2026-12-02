# -*- coding: utf-8 -*-
"""
Генерирует книгу lab7_mlp.xlsx (LibreOffice Calc / Excel): полносвязный перцептрон с одним скрытым
слоем 784 -> H (ReLU) -> 10 (softmax) для MNIST, обучение и статистика целиком формулами.

Листы:
  Summary  - потеря и точность по эпохам (обучение и тест), сверка с NumPy, статистика по последним
             эпохам (среднее, дисперсия, СКО), графики;
  Chebyshev - оценка размера выборки по неравенству Чебышёва N >= sigma^2 / ((1-P) * eps^2),
             таблицы N от eps и P, погрешность оценки по тесту MNIST;
  Curve    - кривая обучения (точность от числа примеров N) по данным learning_curve.py: ошибка,
             дисперсия, доверительный интервал, подгонка err(N) = a*N^(-b) + c и оценка N для цели 0,999;
  Params   - lr, N, H, число эпох, цель по точности, число запусков;
  Training - ВСЕ эпохи на одном листе, блоками друг под другом (блок эпохи k начинается со строки
             1 + k*BAND): веса, прямой и обратный проход по обучающим и тестовым данным;
  data_x, data_y, test_x, test_y - данные.

Веса следующей эпохи = веса предыдущей - lr * градиент (полный пакет). Смещения включены в матрицы:
у входа 785-й столбец из единиц, у скрытого слоя H+1-й.

Запуск (сначала learning_curve.py, чтобы был results/learning_curve.csv):
    python build_sheet.py [--hidden 16] [--epochs 100] [--lr 0.2] [--per-class 20]
Потребуется: pip install openpyxl
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference, ScatterChart, Series
from openpyxl.utils import get_column_letter as L
from openpyxl.worksheet.formula import ArrayFormula

from mnist_data import load_mnist

HERE = Path(__file__).resolve().parent
NIN = 785  # 784 пикселя + единица для смещения
SHEET = "Training"


class Blk:
    """Прямоугольный блок ячеек: левый верхний угол (col, row), размер nr x nc."""

    def __init__(self, col, row, nr, nc):
        self.col, self.row, self.nr, self.nc = col, row, nr, nc

    @property
    def a1(self):
        return f"{L(self.col)}{self.row}:{L(self.col + self.nc - 1)}{self.row + self.nr - 1}"

    def cell(self, i=0, j=0):
        return f"{L(self.col + j)}{self.row + i}"

    def row_a1(self, i):
        return f"{L(self.col)}{self.row + i}:{L(self.col + self.nc - 1)}{self.row + i}"


def put_array(ws, blk, formula):
    ws[blk.cell()] = ArrayFormula(blk.a1, formula)


def pick(x, y, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:per_class] for c in range(10)])
    return x[idx], y[idx]


def write_data(wb, name_x, name_y, x, y):
    wx, wy = wb.create_sheet(name_x), wb.create_sheet(name_y)
    for i in range(len(x)):
        for j in range(784):
            wx.cell(i + 1, j + 1, round(float(x[i, j]), 3))  # нули пишем явно: MMULT не любит пустые ячейки
        wx.cell(i + 1, NIN, 1)
        for c in range(10):
            wy.cell(i + 1, c + 1, 1 if y[i] == c else 0)
        wy.cell(i + 1, 11, int(y[i]))  # метка класса


def layout(H, N, M, r0):
    """Расположение блоков эпохи на листе Training, блок начинается со строки r0."""
    b = {"W1": Blk(1, r0, NIN, H), "W2": Blk(H + 2, r0, H + 1, 10)}
    for i, name in enumerate(["epoch", "loss", "acc", "tacc"]):
        b[name] = Blk(H + 3, r0 + H + 3 + i, 1, 1)  # подпись слева (столбец H+2), значение справа
    col = H + 14
    for name, nr, nc in [("Z1", N, H), ("A1", N, H + 1), ("Z2", N, 10), ("P", N, 10), ("S", N, 1),
                         ("PRED", N, 1), ("DZ2", N, 10), ("DZ1", N, H),
                         ("TZ1", M, H), ("TA1", M, H + 1), ("TZ2", M, 10), ("TPRED", M, 1)]:
        b[name] = Blk(col, r0, nr, nc)
        col += nc + 1
    return b


def write_band(ws, k, b, pb, H, N, M, refs, last):
    """Блок эпохи k: веса, прямой проход (обучение и тест), метрики, градиенты."""
    xr, yr, ycls, txr, tycls, lr = refs
    if pb is None:  # эпоха 0 - начальные веса значениями
        for i in range(NIN):
            for j in range(H):
                ws.cell(b["W1"].row + i, b["W1"].col + j, float(refs_init["W1"][i, j]))
        for i in range(H + 1):
            for j in range(10):
                ws.cell(b["W2"].row + i, b["W2"].col + j, float(refs_init["W2"][i, j]))
    else:  # веса = прошлые веса - lr * градиент
        put_array(ws, b["W1"], f"={pb['W1'].a1}-{lr}*MMULT(TRANSPOSE({xr}),{pb['DZ1'].a1})")
        put_array(ws, b["W2"], f"={pb['W2'].a1}-{lr}*MMULT(TRANSPOSE({pb['A1'].a1}),{pb['DZ2'].a1})")

    # прямой проход, обучающие данные
    put_array(ws, b["Z1"], f"=MMULT({xr},{b['W1'].a1})")
    put_array(ws, Blk(b["A1"].col, b["A1"].row, N, H), f"=IF({b['Z1'].a1}>0,{b['Z1'].a1},0)")
    put_array(ws, b["Z2"], f"=MMULT({b['A1'].a1},{b['W2'].a1})")
    for i in range(N):
        ws.cell(b["A1"].row + i, b["A1"].col + H, 1)  # единица для смещения второго слоя
        zrow = b["Z2"].row_a1(i)
        ws[b["S"].cell(i)] = f"=SUMPRODUCT(EXP({zrow}-MAX({zrow})))"
        for j in range(10):
            ws[b["P"].cell(i, j)] = f"=EXP({b['Z2'].cell(i, j)}-MAX({zrow}))/{b['S'].cell(i)}"
        ws[b["PRED"].cell(i)] = f"=MATCH(MAX({zrow}),{zrow},0)-1"
    # прямой проход, тестовые данные
    put_array(ws, b["TZ1"], f"=MMULT({txr},{b['W1'].a1})")
    put_array(ws, Blk(b["TA1"].col, b["TA1"].row, M, H), f"=IF({b['TZ1'].a1}>0,{b['TZ1'].a1},0)")
    put_array(ws, b["TZ2"], f"=MMULT({b['TA1'].a1},{b['W2'].a1})")
    for i in range(M):
        ws.cell(b["TA1"].row + i, b["TA1"].col + H, 1)
        zrow = b["TZ2"].row_a1(i)
        ws[b["TPRED"].cell(i)] = f"=MATCH(MAX({zrow}),{zrow},0)-1"

    # метрики
    for name, text in [("epoch", "эпоха"), ("loss", "потеря"), ("acc", "точность (обуч.)"), ("tacc", "точность (тест)")]:
        ws.cell(b[name].row, b[name].col - 1, text)
    ws[b["epoch"].cell()] = k
    ws[b["loss"].cell()] = f"=-SUMPRODUCT({yr},LN({b['P'].a1}))/{N}"
    ws[b["acc"].cell()] = f"=SUMPRODUCT(--({b['PRED'].a1}={ycls}))/{N}"
    ws[b["tacc"].cell()] = f"=SUMPRODUCT(--({b['TPRED'].a1}={tycls}))/{M}"

    if not last:  # градиенты (для последней эпохи не нужны)
        put_array(ws, b["DZ2"], f"=({b['P'].a1}-{yr})/{N}")
        w2_no_bias = Blk(b["W2"].col, b["W2"].row, H, 10)
        put_array(ws, b["DZ1"], f"=IF({b['Z1'].a1}>0,MMULT({b['DZ2'].a1},TRANSPOSE({w2_no_bias.a1})),0)")


def numpy_reference(x, y, xt, yt, W1, W2, lr, epochs):
    """Те же вычисления в NumPy: потеря, точность на обучении и на тесте до каждого шага."""
    n, H = len(x), W1.shape[1]
    xa, xta = np.hstack([x, np.ones((n, 1))]), np.hstack([xt, np.ones((len(xt), 1))])
    onehot = np.eye(10)[y]
    out = []
    for _ in range(epochs + 1):
        z1 = xa @ W1
        a1 = np.hstack([np.maximum(z1, 0), np.ones((n, 1))])
        z2 = a1 @ W2
        e = np.exp(z2 - z2.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        tz2 = np.hstack([np.maximum(xta @ W1, 0), np.ones((len(xt), 1))]) @ W2
        out.append((float(-(onehot * np.log(p)).sum() / n), float((z2.argmax(axis=1) == y).mean()),
                    float((tz2.argmax(axis=1) == yt).mean())))
        dz2 = (p - onehot) / n
        dW2 = a1.T @ dz2
        dz1 = (dz2 @ W2[:H].T) * (z1 > 0)
        dW1 = xa.T @ dz1
        W1, W2 = W1 - lr * dW1, W2 - lr * dW2
    return out


def build_curve_sheet(wb, params):
    """Лист Curve: ошибка, дисперсия, ДИ, подгонка степенного закона и оценка N - всё формулами."""
    csv_path = HERE / "results" / "learning_curve.csv"
    if not csv_path.exists():
        sys.exit(f"Нет {csv_path}. Сначала запустите learning_curve.py")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    K = len(rows)
    ws = wb.create_sheet("Curve")
    head = ["N", "Точность на тесте (среднее)", "СКО из CSV (делитель n)", "Точность на обучении",
            "Эпох до остановки", "Ошибка на тесте", "Дисперсия точности (выборочная)", "ДИ по Стьюденту, ±", "ln N", "ln ошибки"]
    for j, h in enumerate(head, 1):
        ws.cell(1, j, h)
    last = K + 1
    for i, r in enumerate(rows, 2):
        ws.cell(i, 1, int(r["N"]))
        ws.cell(i, 2, float(r["test_acc"]))
        ws.cell(i, 3, float(r["test_std"]))
        ws.cell(i, 4, float(r["train_acc"]))
        ws.cell(i, 5, float(r["epochs"]))
        ws.cell(i, 6, f"=1-B{i}")
        ws.cell(i, 7, f"=C{i}^2*{params['seeds']}/({params['seeds']}-1)")  # CSV хранит СКО с делителем n -> поправка n/(n-1)
        ws.cell(i, 8, f"=TINV(1-{params['conf']},{params['seeds']}-1)*SQRT(G{i}/{params['seeds']})")
        ws.cell(i, 9, f"=LN(A{i})")
        ws.cell(i, 10, f"=LN(F{i})")

    # перебор асимптоты c: для каждого c - R^2 линейной регрессии ln(ошибка - c) от ln N
    ws["L1"], ws["M1"] = "c (асимптота ошибки)", "R^2 подгонки"
    n_c = 41
    for i in range(n_c):
        r = i + 2
        ws.cell(r, 12, round(i * 0.0005, 6))
        ws[f"M{r}"] = ArrayFormula(f"M{r}", f"=RSQ(LN($F$2:$F${last}-L{r}),$I$2:$I${last})")
    c_last = n_c + 1
    ws["O1"], ws["P1"] = "Результат подгонки err(N) = a * N^(-b) + c", "значение"
    out = [
        ("c - асимптота ошибки (лучшее R^2)", f"=INDEX(L2:L{c_last},MATCH(MAX(M2:M{c_last}),M2:M{c_last},0))", False),
        ("наклон ln(ошибка - c) от ln N", f"=SLOPE(LN(F2:F{last}-P2),I2:I{last})", True),
        ("пересечение", f"=INTERCEPT(LN(F2:F{last}-P2),I2:I{last})", True),
        ("b", "=-P3", False),
        ("a", "=EXP(P4)", False),
        ("предельная точность 1 - c", "=1-P2", False),
        ("цель по ошибке 1 - цель", f"=1-{params['target']}", False),
        ("N для цели (экстраполяция)", '=IF(P2<P8,(P6/(P8-P2))^(1/P5),"недостижимо при любом N")', False),
    ]
    for i, (name, f, arr) in enumerate(out):
        r = i + 2
        ws.cell(r, 15, name)
        ws[f"P{r}"] = ArrayFormula(f"P{r}", f) if arr else f
    # подгонка только по хвосту (последние 5 точек) без асимптоты
    t0 = max(2, last - 4)
    ws["O11"], ws["P11"] = "Подгонка по хвосту без асимптоты (c = 0)", ""
    ws["O12"], ws["P12"] = "наклон", f"=SLOPE(J{t0}:J{last},I{t0}:I{last})"
    ws["O13"], ws["P13"] = "пересечение", f"=INTERCEPT(J{t0}:J{last},I{t0}:I{last})"
    ws["O14"], ws["P14"] = "N для цели при c = 0", f"=EXP((LN(P8)-P13)/P12)"
    ws["O15"] = "Всего примеров в MNIST (обучение)"
    ws["P15"] = 60000
    ws["O16"], ws["P16"] = "Вывод", '=IF(P2<P8,"цель достижима при N = "&TEXT(P9,"0"),"цель недостижима: предел точности "&TEXT(P7,"0.0000"))'
    # прогноз по подгонке для графика
    ws["K1"] = "Подгонка (a*N^-b + c)"
    for i in range(2, last + 1):
        ws[f"K{i}"] = f"=$P$6*A{i}^(-$P$5)+$P$2"  # a * N^(-b) + c

    ch = ScatterChart()
    ch.title = "Ошибка на тесте от N (лог-лог) и подгонка"
    ch.x_axis.title, ch.y_axis.title = "N", "ошибка"
    ch.x_axis.scaling.logBase = 10
    ch.y_axis.scaling.logBase = 10
    xs = Reference(ws, min_col=1, min_row=2, max_row=last)
    for col, title in [(6, "ошибка на тесте"), (11, "подгонка")]:
        s = Series(Reference(ws, min_col=col, min_row=2, max_row=last), xs, title=title)
        s.marker.symbol = "circle" if col == 6 else "none"
        ch.series.append(s)
    ws.add_chart(ch, "R2")
    return ws, last


def build_cheb_sheet(wb, curve_last, sum_last):
    """Лист Chebyshev: размер выборки по неравенству Чебышёва (2-й закон больших чисел)
    P{|X - MX| >= eps} <= sigma^2 / (N * eps^2)   =>   N >= sigma^2 / ((1 - P) * eps^2).
    X - доля верных ответов, sigma^2 - её дисперсия: не более 0,25, для доли p равна p(1-p)."""
    ws = wb.create_sheet("Chebyshev")
    ws["A1"] = "Размер выборки по неравенству Чебышёва: N >= sigma^2 / ((1 - P) * eps^2)"
    ws["A3"], ws["A4"], ws["A5"], ws["A6"], ws["A7"] = ("Параметры", "Цель по точности p", "Доверительная вероятность P",
                                                        "Требуемая точность eps", "Квантиль нормального z")
    ws["B4"], ws["B5"], ws["B6"] = "=Params!B6", "=Params!B9", "=Params!B10"
    ws["B7"] = "=NORMSINV(1-(1-B5)/2)"
    for j, h in enumerate(["Источник дисперсии", "Доля p", "sigma^2 = p(1-p)", "N по Чебышёву",
                           "N по нормальному приближению"], 1):
        ws.cell(9, j, h)
    src = [
        ("Худший случай (sigma^2 = 0,25)", None, 0.25),
        ("p = цель по точности", "=B4", None),
        ("Лучшая точность эксперимента (лист Curve)", f"=MAX(Curve!B2:B{curve_last})", None),
        ("Лучшая точность сети в таблице на тесте (Summary)", f"=MAX(Summary!D2:D{sum_last})", None),
    ]
    for i, (name, pr, s2) in enumerate(src, 10):
        ws.cell(i, 1, name)
        if pr:
            ws.cell(i, 2, pr)
        ws.cell(i, 3, s2 if s2 is not None else f"=B{i}*(1-B{i})")
        ws.cell(i, 4, f"=C{i}/((1-$B$5)*$B$6^2)")
        ws.cell(i, 5, f"=$B$7^2*C{i}/$B$6^2")

    def grid(row, title, s2_cell):
        ws.cell(row, 1, title)
        ws.cell(row + 1, 1, "eps по строкам, P по столбцам")
        for j, pv in enumerate([0.90, 0.95, 0.99], 2):
            ws.cell(row + 1, j, pv)
        for i, ev in enumerate([0.01, 0.005, 0.0055, 0.002, 0.001, 0.0005], row + 2):
            ws.cell(i, 1, ev)
            for j in range(2, 5):
                ws.cell(i, j, f"={s2_cell}/((1-{L(j)}${row + 1})*$A{i}^2)")

    grid(16, "N при sigma^2 = 0,25 (в зависимости от eps и P)", "$C$10")
    grid(26, "N при sigma^2 = p(1-p), p = цель", "$C$11")
    ws["A36"], ws["B36"] = "Размер тестовой выборки MNIST M", 10000
    ws["A37"], ws["B37"] = "Погрешность eps по Чебышёву при M", "=SQRT(C11/((1-B5)*B36))"
    ws["A38"], ws["B38"] = "Погрешность eps по нормальному приближению при M", "=B7*SQRT(C11/B36)"
    ws["A40"], ws["B40"] = "Сверка с примером (sigma^2=0,25, P=0,99, eps=0,0055)", "=0.25/((1-0.99)*0.0055^2)"
    ws["A42"] = "Вывод"
    ws["B42"] = ('="Для p = "&TEXT(B4,"0.000")&", P = "&TEXT(B5,"0.00")&", eps = "&TEXT(B6,"0.000")'
                 '&" нужно N >= "&TEXT(D11,"0")&" примеров (Чебышёв, sigma^2 = p(1-p)) или "&TEXT(D10,"0")&" (sigma^2 = 0,25)"')
    ws.column_dimensions["A"].width = 60
    return ws


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--per-class", type=int, default=20, help="примеров каждой цифры в обучающей и тестовой выборках")
    ap.add_argument("--window", type=int, default=20, help="число последних эпох для статистики")
    ap.add_argument("--target", type=float, default=0.999)
    ap.add_argument("--seeds", type=int, default=3, help="сколько запусков усреднял learning_curve.py")
    ap.add_argument("--conf", type=float, default=0.99, help="доверительная вероятность P для оценки по Чебышёву")
    ap.add_argument("--eps", type=float, default=0.001, help="требуемая точность оценки доли верных ответов")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    H, E = args.hidden, args.epochs

    xtr, ytr, xte, yte = load_mnist()
    x, y = pick(xtr, ytr, args.per_class, args.seed)
    xt, yt = pick(xte, yte, args.per_class, args.seed)
    x, xt = np.round(x, 3), np.round(xt, 3)
    N, M = len(x), len(xt)
    BAND = max(NIN, N, M) + 5

    rng = np.random.default_rng(args.seed)
    W1 = np.zeros((NIN, H))
    W1[:784] = np.round(rng.standard_normal((784, H)) * np.sqrt(2 / 784), 6)
    W2 = np.zeros((H + 1, 10))
    W2[:H] = np.round(rng.standard_normal((H, 10)) * np.sqrt(2 / H), 6)
    global refs_init
    refs_init = {"W1": W1, "W2": W2}

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    params = wb.create_sheet("Params")
    labels = [("Скорость обучения lr", args.lr), ("Обучающих примеров N", N), ("Скрытых нейронов H", H),
              ("Эпох (шагов градиентного спуска)", E), ("Тестовых примеров M", M),
              ("Цель по точности", args.target), ("Запусков в learning_curve.py", args.seeds),
              ("Высота блока эпохи на листе Training (строк)", BAND),
              ("Доверительная вероятность P", args.conf), ("Требуемая точность оценки eps", args.eps)]
    for i, (k, v) in enumerate(labels, 1):
        params.cell(i, 1, k)
        params.cell(i, 2, v)
    pr = {"seeds": "Params!$B$7", "target": "Params!$B$6", "conf": "Params!$B$9"}

    write_data(wb, "data_x", "data_y", x, y)
    write_data(wb, "test_x", "test_y", xt, yt)
    refs = (f"data_x!$A$1:${L(NIN)}${N}", f"data_y!$A$1:$J${N}", f"data_y!$K$1:$K${N}",
            f"test_x!$A$1:${L(NIN)}${M}", f"test_y!$K$1:$K${M}", "Params!$B$1")

    tr = wb.create_sheet(SHEET)
    blocks = []
    prev = None
    for k in range(E + 1):
        b = layout(H, N, M, 1 + k * BAND)
        write_band(tr, k, b, prev, H, N, M, refs, last=(k == E))
        blocks.append(b)
        prev = b

    _, curve_last = build_curve_sheet(wb, pr)
    build_cheb_sheet(wb, curve_last, E + 2)

    # ----- Summary -----
    ref = numpy_reference(x, y, xt, yt, W1.copy(), W2.copy(), args.lr, E)
    for j, h in enumerate(["Эпоха", "Потеря", "Точность (обучение)", "Точность (тест)", "Потеря (NumPy)",
                           "|Δ потери|", "Точность тест (NumPy)", "|Δ точности|", "Строка блока на листе Training"], 1):
        summary.cell(1, j, h)
    for k in range(E + 1):
        r, b = k + 2, blocks[k]
        summary.cell(r, 1, k)
        summary.cell(r, 2, f"={SHEET}!{b['loss'].cell()}")
        summary.cell(r, 3, f"={SHEET}!{b['acc'].cell()}")
        summary.cell(r, 4, f"={SHEET}!{b['tacc'].cell()}")
        summary.cell(r, 5, ref[k][0])
        summary.cell(r, 6, f"=ABS(B{r}-E{r})")
        summary.cell(r, 7, ref[k][2])
        summary.cell(r, 8, f"=ABS(D{r}-G{r})")
        summary.cell(r, 9, 1 + k * BAND)
    first, last = 2, E + 2
    w0 = max(first, last - args.window + 1)
    s0 = E + 5
    summary.cell(s0, 1, f"Статистика по последним {last - w0 + 1} эпохам")
    for j, h in enumerate(["Показатель", "Потеря", "Точность (обучение)", "Точность (тест)"], 1):
        summary.cell(s0 + 1, j, h)
    for i, (name, fn) in enumerate([("Среднее", "AVERAGE"), ("Медиана", "MEDIAN"), ("Дисперсия", "VARP"),
                                    ("СКО", "STDEVP"), ("Минимум", "MIN"), ("Максимум", "MAX")]):
        summary.cell(s0 + 2 + i, 1, name)
        for col, letter in ((2, "B"), (3, "C"), (4, "D")):
            summary.cell(s0 + 2 + i, col, f"={fn}({letter}{w0}:{letter}{last})")
    e0 = s0 + 9
    summary.cell(e0, 1, "Лучшая точность на тесте за все эпохи")
    summary.cell(e0, 4, f"=MAX(D{first}:D{last})")
    summary.cell(e0 + 1, 1, "Эпоха лучшей точности на тесте")
    summary.cell(e0 + 1, 4, f"=INDEX(A{first}:A{last},MATCH(MAX(D{first}:D{last}),D{first}:D{last},0))")
    summary.cell(e0 + 2, 1, "Макс. расхождение потери с NumPy")
    summary.cell(e0 + 2, 4, f"=MAX(F{first}:F{last})")
    summary.cell(e0 + 3, 1, "Макс. расхождение точности с NumPy")
    summary.cell(e0 + 3, 4, f"=MAX(H{first}:H{last})")
    summary.cell(e0 + 5, 1, "ОЦЕНКА N ДЛЯ ЦЕЛИ")
    summary.cell(e0 + 6, 1, "N по Чебышёву, sigma^2 = 0,25 (лист Chebyshev)")
    summary.cell(e0 + 6, 4, "=Chebyshev!D10")
    summary.cell(e0 + 7, 1, "N по Чебышёву, sigma^2 = p(1-p), p = цель")
    summary.cell(e0 + 7, 4, "=Chebyshev!D11")
    summary.cell(e0 + 8, 1, "N по кривой обучения (экстраполяция, лист Curve)")
    summary.cell(e0 + 8, 4, "=Curve!P9")
    summary.cell(e0 + 9, 1, "Вывод по кривой обучения")
    summary.cell(e0 + 9, 4, "=Curve!P16")

    for title, cols, anchor in [("Потеря по эпохам", [2], "K2"), ("Точность по эпохам", [3, 4], "K20")]:
        ch = LineChart()
        ch.title = title
        ch.varyColors = False  # иначе серия красится по точкам, и в легенде появляются номера эпох
        ch.x_axis.title = "эпоха"
        for c in cols:
            ch.add_data(Reference(summary, min_col=c, min_row=1, max_row=last), titles_from_data=True)
        ch.set_categories(Reference(summary, min_col=1, min_row=first, max_row=last))
        summary.add_chart(ch, anchor)

    out = HERE / "lab7_mlp.xlsx"
    wb.save(out)
    print(f"Сохранено {out}: N={N}, M={M}, H={H}, эпох={E}, lr={args.lr}, строк на листе Training ~{(E + 1) * BAND}")
    print("Ожидаемая (NumPy) потеря по эпохам:", [round(v[0], 3) for v in ref[:5]], "...", round(ref[-1][0], 3))
    print(f"Ожидаемая точность в последней эпохе: обучение {ref[-1][1]:.3f}, тест {ref[-1][2]:.3f}")
    print("Откройте файл в LibreOffice, нажмите Ctrl+Shift+F9 (пересчёт) и сохраните.")


if __name__ == "__main__":
    main()
