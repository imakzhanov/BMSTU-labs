# -*- coding: utf-8 -*-
"""Полносвязный перцептрон с одним скрытым слоем на NumPy: 784 -> H (ReLU) -> 10 (softmax).
Те же формулы, что реализуются на листах в build_sheet.py."""

import numpy as np


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, hidden: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.standard_normal((784, hidden)) * np.sqrt(2 / 784)  # инициализация He
        self.b1 = np.zeros(hidden)
        self.W2 = rng.standard_normal((hidden, 10)) * np.sqrt(2 / hidden)
        self.b2 = np.zeros(10)

    def forward(self, x):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        return z1, a1, a1 @ self.W2 + self.b2

    def predict(self, x):
        return self.forward(x)[2].argmax(axis=1)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    def step(self, x, y, lr):
        """Один шаг градиентного спуска по пакету (x, y). Возвращает потерю до шага."""
        n = len(x)
        z1, a1, z2 = self.forward(x)
        p = softmax(z2)
        loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean())
        dz2 = p
        dz2[np.arange(n), y] -= 1
        dz2 /= n
        dW2, db2 = a1.T @ dz2, dz2.sum(axis=0)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        dW1, db1 = x.T @ dz1, dz1.sum(axis=0)
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        return loss


def train(model, x, y, epochs, lr, batch=64, rng=None, stop_acc=None):
    """Мини-пакетный SGD. Если задан stop_acc, останавливается, когда точность на обучающей выборке
    достигла stop_acc. Возвращает число выполненных эпох."""
    rng = rng or np.random.default_rng(0)
    n = len(x)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            model.step(x[idx], y[idx], lr)
        if stop_acc is not None and model.accuracy(x, y) >= stop_acc:
            return epoch
    return epochs
