import numpy as np
from scipy.spatial.distance import cdist

# Словарь типов мер для отчетов
MEASURES = {
    "euclid": "Евклидово расстояние",
    "jaccard": "Взвешенное расстояние Жаккара",
    "pearson": "Корреляционное расстояние Пирсона"
}


def pairwise_distance(A, B, measure):
    """
    Вычисляет матрицу расстояний между наборами векторов A и B.
    Результат: np.ndarray формы [len(A), len(B)]
    """
    if measure == "euclid":
        # Евклидово расстояние: sqrt(sum((x-y)^2))
        # Используем формулу: ||x-y||^2 = ||x||^2 + ||y||^2 - 2*x.y
        a_sq = np.sum(A ** 2, axis=1).reshape(-1, 1)
        b_sq = np.sum(B ** 2, axis=1).reshape(1, -1)
        dist_sq = a_sq + b_sq - 2 * np.dot(A, B.T)
        # Защита от отрицательных значений из-за точности float
        return np.sqrt(np.maximum(dist_sq, 0))

    elif measure == "jaccard":
        if (A < 0).any() or (B < 0).any():
            raise ValueError("Взвешенное расстояние Жаккара требует неотрицательных частот")
        # Суммы минимумов и максимумов выражаются через L1 и полную массу.
        l1 = cdist(A, B, metric="cityblock")
        mass = A.sum(axis=1)[:, None] + B.sum(axis=1)[None, :]
        return np.divide(2 * l1, mass + l1, out=np.zeros_like(l1), where=mass + l1 > 0)

    elif measure == "pearson":
        # Коэффициент Пирсона: r = cov(x, y) / (std(x) * std(y))
        # Расстояние d = 1 - r
        # Центрирование данных (вычитаем среднее по строкам)
        A_centered = A - np.mean(A, axis=1, keepdims=True)
        B_centered = B - np.mean(B, axis=1, keepdims=True)

        # Нормировка на L2-норму (стандартное отклонение * sqrt(n))
        a_norm = np.linalg.norm(A_centered, axis=1, keepdims=True)
        b_norm = np.linalg.norm(B_centered, axis=1, keepdims=True)

        # Защита от нулевого стандартного отклонения
        A_normed = np.divide(A_centered, a_norm, out=np.zeros_like(A_centered), where=a_norm != 0)
        B_normed = np.divide(B_centered, b_norm, out=np.zeros_like(B_centered), where=b_norm != 0)

        # Матричное умножение нормированных векторов дает корреляцию r
        r = np.dot(A_normed, B_normed.T)
        # r лежит в [-1; 1], d = 1 - r в [0; 2] (обрезаем погрешность float)
        return np.clip(1.0 - r, 0.0, 2.0)

    else:
        raise ValueError(f"Unknown measure: {measure}")
