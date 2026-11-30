"""Чтение локального набора MNIST в формате IDX."""

import gzip
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np


RAW = Path(__file__).resolve().parent / "data" / "MNIST" / "raw"

FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)


def prepare_raw_for_notebook():
    """Torchvision читает распакованные IDX-файлы."""
    for name in FILES:
        target = RAW / name
        if target.is_file():
            continue
        with gzip.open(RAW / (name + ".gz"), "rb") as source, NamedTemporaryFile(dir=RAW, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                shutil.copyfileobj(source, temp)
                temp.close()
                temp_path.replace(target)
            finally:
                temp.close()
                temp_path.unlink(missing_ok=True)


def read_idx(name, header_bytes):
    file = RAW / name
    if file.is_file():
        return np.fromfile(file, dtype=np.uint8, offset=header_bytes)
    with gzip.open(RAW / (name + ".gz"), "rb") as stream:
        return np.frombuffer(stream.read(), dtype=np.uint8, offset=header_bytes)


def data():
    train_images = read_idx("train-images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255
    train_labels = read_idx("train-labels-idx1-ubyte", 8).astype(np.int64)
    test_images = read_idx("t10k-images-idx3-ubyte", 16).reshape(-1, 784).astype(np.float32) / 255
    test_labels = read_idx("t10k-labels-idx1-ubyte", 8).astype(np.int64)
    return train_images, train_labels, test_images, test_labels
