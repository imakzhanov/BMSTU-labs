# -*- coding: utf-8 -*-
"""Загрузка MNIST (один раз, потом из кэша lab7/data/mnist.npz)."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def load_mnist():
    """Возвращает (x_train, y_train, x_test, y_test): x - float32 в [0, 1] формы (n, 784), y - int."""
    cache = DATA / "mnist.npz"
    if cache.exists():
        d = np.load(cache)
        return d["xtr"], d["ytr"], d["xte"], d["yte"]
    DATA.mkdir(exist_ok=True)
    try:
        from torchvision import datasets
        tr = datasets.MNIST(root=str(DATA), train=True, download=True)
        te = datasets.MNIST(root=str(DATA), train=False, download=True)
        xtr, ytr = tr.data.numpy().reshape(-1, 784), tr.targets.numpy()
        xte, yte = te.data.numpy().reshape(-1, 784), te.targets.numpy()
    except ImportError:  # запасной вариант без torchvision
        from sklearn.datasets import fetch_openml
        x, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, data_home=str(DATA))
        y = y.astype(int)
        xtr, ytr, xte, yte = x[:60000], y[:60000], x[60000:], y[60000:]
    xtr = (xtr / 255.0).astype(np.float32)
    xte = (xte / 255.0).astype(np.float32)
    ytr, yte = ytr.astype(int), yte.astype(int)
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte
