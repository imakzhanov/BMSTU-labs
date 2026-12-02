# -*- coding: utf-8 -*-
"""Тот же перцептрон, что в mlp_numpy.py, на PyTorch (CUDA, MPS или CPU).
Веса инициализируются тем же кодом NumPy, порядок перемешивания тоже берётся из NumPy,
поэтому от версии на NumPy результат отличается только арифметикой float32."""

import numpy as np
import torch
import torch.nn.functional as F

from mlp_numpy import MLP as NumpyMLP


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


class MLP:
    def __init__(self, hidden: int, seed: int = 0, device: str = "auto"):
        self.device = pick_device(device)
        ref = NumpyMLP(hidden, seed)
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        self.W1, self.b1, self.W2, self.b2 = t(ref.W1), t(ref.b1), t(ref.W2), t(ref.b2)

    def forward(self, x):
        z1 = x @ self.W1 + self.b1
        a1 = torch.relu(z1)
        return z1, a1, a1 @ self.W2 + self.b2

    def predict(self, x):
        return self.forward(x)[2].argmax(dim=1)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).float().mean())

    def step(self, x, y, lr):
        n = len(x)
        z1, a1, z2 = self.forward(x)
        p = torch.softmax(z2, dim=1)
        loss = F.nll_loss(torch.log(p + 1e-12), y)
        dz2 = p.clone()
        dz2[torch.arange(n, device=x.device), y] -= 1
        dz2 /= n
        dW2, db2 = a1.T @ dz2, dz2.sum(dim=0)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        dW1, db1 = x.T @ dz1, dz1.sum(dim=0)
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        return loss


def to_device(model, x, y):
    return (torch.as_tensor(x, dtype=torch.float32, device=model.device),
            torch.as_tensor(y, dtype=torch.long, device=model.device))


def train(model, x, y, epochs, lr, batch=64, rng=None, stop_acc=None):
    """Мини-пакетный SGD, как в mlp_numpy.train. x, y — массивы NumPy; на устройство переносятся один раз."""
    rng = rng or np.random.default_rng(0)
    n = len(x)
    xt, yt = to_device(model, x, y)
    for epoch in range(1, epochs + 1):
        order = torch.as_tensor(rng.permutation(n), device=model.device)
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            model.step(xt[idx], yt[idx], lr)
        if stop_acc is not None and model.accuracy(xt, yt) >= stop_acc:
            return epoch
    return epochs
