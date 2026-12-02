import numpy as np
from distances import pairwise_distance


def kmeans(X, k, measure, n_init=10, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    best_res = None
    min_inertia = float('inf')

    for _ in range(n_init):
        centers = X[rng.choice(len(X), size=k, replace=False)].copy()

        labels = np.full(X.shape[0], -1, dtype=int)
        n_iter = 0
        for iteration in range(max_iter):
            n_iter = iteration + 1
            # Шаг назначения: ближайший центр
            dists = pairwise_distance(X, centers, measure)
            new_labels = np.argmin(dists, axis=1)

            if np.array_equal(labels, new_labels):
                break
            labels = new_labels

            # Шаг пересчета центров (среднее арифметическое)
            for j in range(k):
                cluster_pts = X[labels == j]
                if len(cluster_pts) > 0:
                    centers[j] = np.mean(cluster_pts, axis=0)
                else:
                    # Обработка пустого кластера: берем точку, самую далекую от своего центра
                    d_to_own = np.min(pairwise_distance(X, centers, measure), axis=1)
                    idx_far = np.argmax(d_to_own)
                    centers[j] = X[idx_far]
                    labels[idx_far] = j

        # Метки согласуем с итоговыми центрами, критерий: сумма расстояний до ближайших центров
        final_dists = pairwise_distance(X, centers, measure)
        labels = np.argmin(final_dists, axis=1)
        inertia = float(np.min(final_dists, axis=1).sum())

        if inertia < min_inertia:
            min_inertia = inertia
            best_res = {"labels": labels, "centers": centers.copy(), "inertia": inertia, "n_iter": n_iter}

    return best_res


def _memberships(d_sq, m):
    """u_ij = 1 / sum_l (d_ij / d_il)^(2/(m-1)); d_sq - квадраты расстояний [n, c].
    Для точки, совпавшей с центром (d = 0), принадлежность 1 этому центру, остальные 0."""
    n, c = d_sq.shape
    U = np.zeros((n, c))
    zero = d_sq <= 1e-24
    has_zero = zero.any(axis=1)

    # обычные строки: (d_ij/d_il)^(2/(m-1)) = (d_ij^2 / d_il^2)^(1/(m-1))
    regular = ~has_zero
    if regular.any():
        p = 1.0 / (m - 1.0)
        ratio = (d_sq[regular][:, :, None] / d_sq[regular][:, None, :]) ** p   # [n, c, c]
        U[regular] = 1.0 / ratio.sum(axis=2)

    # строки с d = 0: вся принадлежность делится поровну между совпавшими центрами
    if has_zero.any():
        z = zero[has_zero].astype(float)
        U[has_zero] = z / z.sum(axis=1, keepdims=True)
    return U


def cmeans(X, c, measure, m=2.0, n_init=1, max_iter=100, tol=1e-5, seed=42):
    rng = np.random.default_rng(seed)
    best_res = None
    min_cost = float('inf')

    def update_centers(memberships, old_centers):
        power = memberships ** m
        masses = power.sum(axis=0)[:, None]
        return np.divide(power.T @ X, masses, out=old_centers.copy(), where=masses > 0)

    for _ in range(n_init):
        # Начальная матрица принадлежностей U (случайная, сумма строк = 1)
        U = rng.dirichlet([1.0] * c, size=X.shape[0])
        centers = X[rng.choice(len(X), size=c, replace=False)].copy()
        n_iter = 0

        for iteration in range(max_iter):
            n_iter = iteration + 1
            # Расчет центров: v_j = sum(u_ij^m * x_i) / sum(u_ij^m)
            centers = update_centers(U, centers)

            # Обновление матрицы принадлежностей по расстояниям выбранной меры
            d_sq = pairwise_distance(X, centers, measure) ** 2
            U_new = _memberships(d_sq, m)

            delta = np.max(np.abs(U_new - U))
            U = U_new
            if delta < tol:
                break

        # Целевая функция J = sum(u_ij^m * d_ij^2) для согласованной пары (U, центры)
        um = U ** m
        centers = update_centers(U, centers)
        final_dists_sq = pairwise_distance(X, centers, measure) ** 2
        cost = float(np.sum(um * final_dists_sq))

        if cost < min_cost:
            min_cost = cost
            best_res = {"u": U, "labels": np.argmax(U, axis=1), "centers": centers, "inertia": cost,
                        "n_iter": n_iter}

    return best_res
