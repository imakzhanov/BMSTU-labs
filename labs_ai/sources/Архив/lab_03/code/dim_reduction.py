#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Уменьшение пространства признаков векторов документов и кластеров:
    1) метод главных компонент (PCA);
    2) метод AdDel (Add-Del, последовательное добавление / удаление признаков);
    3) UMAP.

Скрипт лежит в корневой папке рядом с папками нейросетей и не зависит от
места запуска: все пути считаются от расположения файла.

Вход (для каждой нейросети из SOURCES):
    <нейросеть>/results/<тема>/
        <тема>.json   - вектор КЛАСТЕРА (имя файла совпадает с именем папки)
        <файл>.json   - векторы документов
    В каждом json четыре раздела: word_forms, lemmas, ngrams, dependencies;
    в каждом "vector" = {признак: частота}.

Выход (папка ./reduction):
    <нейросеть>/<раздел>.json            - результаты трёх методов
    <нейросеть>/<раздел>_overview.png    - PCA, UMAP, дисперсия, ход AdDel
    <нейросеть>/<раздел>_clusters.png    - PCA и UMAP, раскрашенные найденными
                                           кластерами (лучшая конфигурация из
                                           ./clustering, если она есть)
    _compare_quality.png                 - качество методов по нейросетям
    _compare_clustering.png              - чистота кластеризации (purity), k
    tables/quality.csv, pca_variance.csv, addel_features.csv, clustering.csv
    tables/tables.md                     - те же таблицы в виде Markdown
    _summary.json                        - сводка качества методов

Запуск:
    python dim_reduction.py              # результат в ./reduction
    python dim_reduction.py <папка>      # результат в другую папку

--------------------------------------------------------------------------
Как это устроено
--------------------------------------------------------------------------
Для каждой пары (нейросеть, раздел) строится ОДНА выборка из документов всех
тем (около 50 точек). Так методы работают на достаточном числе объектов, а
не на 7-8 документах одной темы. Векторы кластеров в обучении не
участвуют: они проецируются в уже построенное пространство.

Признаки (столбцы) - объединение ключей всех векторов раздела. Значение
каждого вектора переводится в относительную частоту (частота / сумма частот
вектора), чтобы длина документа не определяла результат.

PCA     sklearn.decomposition.PCA, центрирование по документам, до 10
        компонент (не больше числа документов - 1). Кластеры проецируются
        методом transform. Сохраняются доли объяснённой дисперсии и
        признаки с наибольшими нагрузками на каждую компоненту.

AdDel   Жадный отбор подмножества из N_FEATURES_ADDEL признаков. Критерий
        качества J(S) = tr( (Sw_S + a*I)^-1 * Sb_S ) - след отношения
        межклассовой и внутриклассовой матриц рассеяния (критерий
        Фишера-Лоулиса-Хотеллинга) для подмножества S; классы - темы.
        Цикл: n_add раз добавляем признак с наибольшим J, затем n_del раз
        удаляем наименее полезный (n_add > n_del), пока |S| < N. После
        достижения N выполняется уточнение: обмен «удалить худший /
        добавить лучший» пока J растёт. Чтобы перебор был быстрым,
        кандидаты предварительно сокращаются до N_POOL признаков с
        наибольшим отношением межклассовой дисперсии к внутриклассовой.
        Метод использует метки тем (обучение с учителем).

UMAP    umap-learn, 2 компоненты, метрика cosine, n_neighbors = min(15,
        n - 1), min_dist = 0.1, random_state = 42. Кластеры проецируются
        методом transform.

Оценка качества каждого пространства (для сравнения методов):
        точность 1-NN с исключением по одному (leave-one-out) по темам и
        коэффициент силуэта. Для AdDel оценка оптимистична, так как признаки
        отбирались по меткам тех же документов.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import umap

warnings.filterwarnings("ignore")


# ==========================================================================
# Настройки
# ==========================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = (
    Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SCRIPT_DIR / "results"
)

SOURCES = ["deepseek", "gigachat", "Korolev_K5", "Qwen_3.7_Plus"]
RESULTS_SUBDIR = "results"
SECTIONS = ["word_forms", "lemmas", "ngrams", "dependencies"]

RANDOM_STATE = 42

# PCA
N_COMPONENTS_PCA = 10
TOP_LOADINGS = 10

# AdDel
N_FEATURES_ADDEL = 50      # размер итогового подмножества признаков
N_POOL = 300               # число кандидатов после предварительного отсева
N_ADD = 3                  # сколько признаков добавляем за цикл
N_DEL = 1                  # сколько удаляем за цикл (N_DEL < N_ADD)
MAX_REFINE = 20            # максимум шагов уточнения обменом
RIDGE = 1e-1               # регуляризация матрицы Sw (Sw + a*I, a = RIDGE * средняя диагональ)

# UMAP
N_COMPONENTS_UMAP = 2
UMAP_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = "cosine"


# ==========================================================================
# Чтение данных
# ==========================================================================
def load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"  [!] {path}: {e}")
        return None


def split_theme_files(theme_dir: Path):
    """(файл кластера, [файлы документов]); кластер - файл с именем папки."""
    theme_name = theme_dir.name.strip().lower()
    cluster_file = None
    documents = []
    for f in sorted(theme_dir.glob("*.json")):
        if f.stem.strip().lower() == theme_name:
            cluster_file = f
        else:
            documents.append(f)
    return cluster_file, documents


def collect_source(src_dir: Path):
    """
    Возвращает (docs, clusters): списки словарей
    {"theme", "file", "data"} для документов и кластеров всех тем.
    """
    docs, clusters = [], []
    for theme_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        cluster_file, doc_files = split_theme_files(theme_dir)
        for f in doc_files:
            data = load_json(f)
            if data is not None:
                docs.append({"theme": theme_dir.name, "file": f.name,
                             "data": data})
        if cluster_file is not None:
            data = load_json(cluster_file)
            if data is not None:
                clusters.append({"theme": theme_dir.name,
                                 "file": cluster_file.name, "data": data})
    return docs, clusters


def build_matrices(docs, clusters, section):
    """
    Матрицы относительных частот: (n_docs x F) и (n_clusters x F) и список
    признаков. Пустые векторы пропускаются.
    """
    def vec(item):
        return ((item["data"].get(section) or {}).get("vector")) or {}

    docs = [d for d in docs if vec(d)]
    clusters = [c for c in clusters if vec(c)]
    keys = set()
    for item in docs + clusters:
        keys.update(vec(item).keys())
    keys = sorted(keys)
    index = {k: i for i, k in enumerate(keys)}

    def to_matrix(items):
        m = np.zeros((len(items), len(keys)), dtype=np.float64)
        for i, item in enumerate(items):
            for k, c in vec(item).items():
                m[i, index[k]] = float(c)
            s = m[i].sum()
            if s > 0:
                m[i] /= s  # относительные частоты
        return m

    return docs, clusters, to_matrix(docs), to_matrix(clusters), keys


# ==========================================================================
# Оценка качества пространства
# ==========================================================================
def knn_loo_accuracy(coords: np.ndarray, labels: np.ndarray) -> float:
    """Точность 1-NN (евклидово расстояние), исключая объект из обучения."""
    n = coords.shape[0]
    if n < 2:
        return 0.0
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nearest = d.argmin(axis=1)
    return float(np.mean(labels[nearest] == labels))


def quality(coords: np.ndarray, labels: np.ndarray) -> dict:
    result = {"knn_loo_accuracy": knn_loo_accuracy(coords, labels)}
    try:
        result["silhouette"] = float(silhouette_score(coords, labels))
    except Exception:
        result["silhouette"] = None
    return result


# ==========================================================================
# PCA
# ==========================================================================
def run_pca(X, Xc, keys, labels):
    n, f = X.shape
    n_comp = max(1, min(N_COMPONENTS_PCA, n - 1, f))
    pca = PCA(n_components=n_comp, svd_solver="full",
              random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    coords_c = pca.transform(Xc) if len(Xc) else np.zeros((0, n_comp))

    loadings = []
    for comp in pca.components_:
        top = np.argsort(-np.abs(comp))[:TOP_LOADINGS]
        loadings.append([{"feature": keys[i], "loading": float(comp[i])}
                         for i in top])

    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    return {
        "n_components": int(n_comp),
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance": cum.tolist(),
        "coordinates": coords.tolist(),
        "cluster_coordinates": coords_c.tolist(),
        "top_loadings": loadings,
        "quality": quality(coords, labels),
    }, coords, coords_c


# ==========================================================================
# AdDel
# ==========================================================================
def _scatter_matrices(Z, labels):
    """Матрицы рассеяния (межклассовая Sb, внутриклассовая Sw) по Z."""
    n, p = Z.shape
    grand = Z.mean(axis=0)
    Sb = np.zeros((p, p))
    Sw = np.zeros((p, p))
    for c in np.unique(labels):
        Zc = Z[labels == c]
        mc = Zc.mean(axis=0)
        diff = (mc - grand)[:, None]
        Sb += len(Zc) * (diff @ diff.T)
        D = Zc - mc
        Sw += D.T @ D
    return Sb / n, Sw / n


def _criterion(Sb, Sw, subset):
    """J(S) = tr((Sw_S + a*I)^-1 Sb_S)."""
    idx = np.array(subset)
    sb = Sb[np.ix_(idx, idx)]
    sw = Sw[np.ix_(idx, idx)]
    lam = RIDGE * np.trace(sw) / len(idx) + 1e-12
    try:
        return float(np.trace(np.linalg.solve(sw + lam * np.eye(len(idx)), sb)))
    except np.linalg.LinAlgError:
        return -np.inf


def run_addel(X, Xc, keys, labels):
    n, f = X.shape
    k_target = min(N_FEATURES_ADDEL, f)

    # --- предварительный отсев кандидатов (отношение дисперсий) ---
    std = X.std(axis=0)
    alive = np.where(std > 0)[0]
    if len(alive) == 0:
        return None, None, None
    grand = X[:, alive].mean(axis=0)
    between = np.zeros(len(alive))
    within = np.zeros(len(alive))
    for c in np.unique(labels):
        Xc_ = X[labels == c][:, alive]
        mc = Xc_.mean(axis=0)
        between += len(Xc_) * (mc - grand) ** 2
        within += ((Xc_ - mc) ** 2).sum(axis=0)
    ratio = between / (within + 1e-12)
    pool = alive[np.argsort(-ratio)[:min(N_POOL, len(alive))]]
    k_target = min(k_target, len(pool))

    # --- стандартизация кандидатов и матрицы рассеяния ---
    Z = (X[:, pool] - X[:, pool].mean(axis=0)) / X[:, pool].std(axis=0)
    Sb, Sw = _scatter_matrices(Z, labels)

    all_ids = list(range(len(pool)))
    S = []

    def add_best():
        best, best_j = None, -np.inf
        for c in all_ids:
            if c in S:
                continue
            j = _criterion(Sb, Sw, S + [c])
            if j > best_j:
                best, best_j = c, j
        S.append(best)
        return best_j

    def delete_worst():
        best_idx, best_j = None, -np.inf
        for pos in range(len(S)):
            rest = S[:pos] + S[pos + 1:]
            j = _criterion(Sb, Sw, rest)
            if j > best_j:
                best_idx, best_j = pos, j
        removed = S.pop(best_idx)
        return removed, best_j

    # --- основной цикл: добавить N_ADD, удалить N_DEL ---
    history = []
    guard = 0
    while len(S) < k_target and guard < 10 * k_target + 10:
        guard += 1
        for _ in range(min(N_ADD, k_target - len(S))):
            add_best()
        if len(S) < k_target and len(S) > N_DEL:
            for _ in range(N_DEL):
                delete_worst()
        history.append({"size": len(S), "J": _criterion(Sb, Sw, S)})

    # --- уточнение обменом ---
    j_cur = _criterion(Sb, Sw, S)
    for _ in range(MAX_REFINE):
        backup = list(S)
        delete_worst()
        add_best()
        j_new = _criterion(Sb, Sw, S)
        if j_new > j_cur + 1e-12:
            j_cur = j_new
            history.append({"size": len(S), "J": j_cur, "refine": True})
        else:
            S[:] = backup
            break

    selected = [int(pool[i]) for i in S]
    coords = X[:, selected]
    coords_c = Xc[:, selected] if len(Xc) else np.zeros((0, len(selected)))
    return {
        "n_features_selected": len(selected),
        "criterion": "J = tr((Sw + aI)^-1 Sb), классы - темы",
        "criterion_value": float(j_cur),
        "n_candidates": int(len(pool)),
        "selected_features": [keys[i] for i in selected],
        "history": history,
        "coordinates": coords.tolist(),
        "cluster_coordinates": coords_c.tolist(),
        "uses_labels": True,
        "quality": quality(coords, labels),
    }, coords, coords_c


# ==========================================================================
# UMAP
# ==========================================================================
def run_umap(X, Xc, labels):
    n, f = X.shape
    if n < 4 or f < 2:
        return None, None, None
    n_comp = max(2, min(N_COMPONENTS_UMAP, n - 2))
    n_neighbors = max(2, min(UMAP_NEIGHBORS, n - 1))
    try:
        reducer = umap.UMAP(
            n_components=n_comp, n_neighbors=n_neighbors,
            min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC,
            random_state=RANDOM_STATE,
        )
        coords = reducer.fit_transform(X)
    except Exception as e:
        print(f"    [!] UMAP: {e}")
        return None, None, None

    coords_c = np.zeros((0, n_comp))
    if len(Xc):
        try:
            coords_c = reducer.transform(Xc)
        except Exception as e:
            print(f"    [!] UMAP transform кластеров: {e}")

    return {
        "n_components": int(n_comp),
        "n_neighbors": int(n_neighbors),
        "min_dist": UMAP_MIN_DIST,
        "metric": UMAP_METRIC,
        "coordinates": coords.tolist(),
        "cluster_coordinates": coords_c.tolist(),
        "quality": quality(coords, labels),
    }, coords, coords_c


# ==========================================================================
# Оформление графиков и таблицы для отчёта (нужен matplotlib; без него
# графики пропускаются, таблицы всё равно создаются)
# ==========================================================================
# Категориальная палитра: порядок фиксирован, цвет закреплён за темой.
# Цвета различимы и при цветовой слепоте; дополнительно тема кодируется
# формой маркера, поэтому график читается и в чёрно-белой печати.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
           "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
# Для кластеров нужно до 10 цветов: к палитре добавлены два нейтральных
CLUSTER_COLORS = PALETTE + ["#6b6a66", "#a0522d"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ_COLORS = ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"]  # один оттенок

METHOD_NAMES = {"original": "Исходное пространство", "pca": "PCA",
                "addel": "AdDel", "umap": "UMAP"}
SECTION_NAMES = {"word_forms": "словоформы", "lemmas": "начальные формы",
                 "ngrams": "n-граммы", "dependencies": "зависимости"}
ALGO_NAMES = {"kmeans": "k-средних", "cmeans": "c-средних"}
MEASURE_NAMES = {"metric": "метрическая", "correlation": "корреляционная",
                 "associative": "ассоциативная"}


def get_plt():
    """Возвращает pyplot с единым стилем или None, если нет matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "legend.frameon": False,
    })
    return plt


def theme_style(themes, theme):
    i = themes.index(theme) if theme in themes else 0
    return PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]


def scatter_by_theme(ax, coords, coords_c, doc_themes, cl_themes, themes):
    """Документы: цвет и маркер по теме; звёзды - векторы кластеров."""
    doc_themes = np.array(doc_themes)
    for t in themes:
        color, marker = theme_style(themes, t)
        pts = coords[doc_themes == t]
        ax.scatter(pts[:, 0], pts[:, 1], color=color, marker=marker, s=60,
                   edgecolors=SURFACE, linewidths=1.2, zorder=3)
    if coords_c is not None and len(coords_c) and coords_c.shape[1] >= 2:
        for c, t in zip(coords_c, cl_themes):
            color, _ = theme_style(themes, t)
            ax.scatter(c[0], c[1], color=color, marker="*", s=420,
                       edgecolors=INK, linewidths=1.3, zorder=5)


def theme_legend_handles(plt, themes, with_star=True):
    from matplotlib.lines import Line2D
    handles = []
    for t in themes:
        color, marker = theme_style(themes, t)
        handles.append(Line2D([], [], color=color, marker=marker, ls="",
                              markersize=8, label=t))
    if with_star:
        handles.append(Line2D([], [], color="#bdbcb6", marker="*", ls="",
                              markersize=14, markeredgecolor=INK,
                              label="вектор кластера (тема)"))
    return handles


def _no_data(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", color=INK2,
            transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def save_overview(plt, path, src, section, it):
    """Сводный рисунок: PCA, UMAP, доля дисперсии, ход AdDel."""
    themes = it["themes"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    fig.suptitle(f"{src}: {SECTION_NAMES[section]} - уменьшение "
                 f"размерности ({it['n_docs']} документов, "
                 f"{it['n_features']} признаков)",
                 fontsize=14, fontweight="bold", x=0.02, ha="left")

    # --- PCA ---
    ax = axes[0, 0]
    ev = it["pca_evr"]
    scatter_by_theme(ax, it["pca_xy"], it["pca_xyc"], it["doc_themes"],
                     it["cl_themes"], themes)
    ax.set_xlabel(f"PC1 ({ev[0] * 100:.1f}% дисперсии)")
    ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}% дисперсии)" if len(ev) > 1
                  else "PC2")
    ax.set_title(f"PCA   1-NN = {it['quality']['pca']['knn_loo_accuracy']:.2f}",
                 loc="left")

    # --- UMAP ---
    ax = axes[0, 1]
    if it["umap_xy"] is not None:
        scatter_by_theme(ax, it["umap_xy"], it["umap_xyc"], it["doc_themes"],
                         it["cl_themes"], themes)
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        q = it["quality"]["umap"]["knn_loo_accuracy"]
        ax.set_title(f"UMAP   1-NN = {q:.2f}", loc="left")
    else:
        ax.set_title("UMAP", loc="left")
        _no_data(ax, "UMAP недоступен")

    # --- доля дисперсии PCA ---
    ax = axes[1, 0]
    xs = np.arange(1, len(ev) + 1)
    ax.bar(xs, np.array(ev) * 100, color=PALETTE[0], width=0.62,
           label="доля компоненты")
    ax.plot(xs, np.cumsum(ev) * 100, color="#184f95", marker="o", lw=2,
            label="накопленная доля")
    ax.set_xticks(xs)
    ax.set_xlabel("номер главной компоненты")
    ax.set_ylabel("объяснённая дисперсия, %")
    ax.set_ylim(0, max(np.cumsum(ev)[-1] * 100 * 1.15, 10))
    ax.legend(loc="upper left")
    ax.set_title("PCA: объяснённая дисперсия", loc="left")

    # --- ход AdDel ---
    ax = axes[1, 1]
    hist = it["addel_hist"]
    if hist:
        ys = [h["J"] for h in hist]
        ax.plot(range(1, len(ys) + 1), ys, color=PALETTE[1], marker="o", lw=2)
        ax.set_xlabel("шаг алгоритма (цикл добавления/удаления, затем обмен)")
        ax.set_ylabel("критерий J(S)")
        ax.text(0.97, 0.06,
                f"итог: J = {ys[-1]:.1f}, {it['addel_n']} признаков",
                transform=ax.transAxes, ha="right", color=INK)
        q = it["quality"]["addel"]["knn_loo_accuracy"]
        ax.set_title(f"AdDel: рост критерия   1-NN = {q:.2f}", loc="left")
    else:
        ax.set_title("AdDel", loc="left")
        _no_data(ax, "AdDel недоступен")

    fig.legend(handles=theme_legend_handles(plt, themes), loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_cluster_view(plt, path, src, section, it, best):
    """PCA и UMAP: цвет - найденный кластер, маркер - настоящая тема."""
    from matplotlib.lines import Line2D
    themes = it["themes"]
    labels = np.array([best["assignments"].get(f, -1) for f in it["doc_files"]])
    cl_ids = sorted(set(labels.tolist()))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.suptitle(
        f"{src}: {SECTION_NAMES[section]} - {ALGO_NAMES[best['algo']]}, "
        f"{MEASURE_NAMES[best['measure']]} мера, k = {best['k']}, "
        f"чистота = {best['purity']:.2f}",
        fontsize=13, fontweight="bold", x=0.02, ha="left")

    for ax, key, name in ((axes[0], "pca_xy", "PCA"),
                          (axes[1], "umap_xy", "UMAP")):
        coords = it[key]
        if coords is None:
            ax.set_title(name, loc="left")
            _no_data(ax, f"{name} недоступен")
            continue
        for i, t in enumerate(themes):
            _, marker = theme_style(themes, t)
            for cid in cl_ids:
                mask = (np.array(it["doc_themes"]) == t) & (labels == cid)
                if mask.any():
                    ax.scatter(coords[mask, 0], coords[mask, 1],
                               color=CLUSTER_COLORS[cid % len(CLUSTER_COLORS)],
                               marker=marker, s=70, edgecolors=SURFACE,
                               linewidths=1.2, zorder=3)
        ax.set_xlabel(f"{name}-1")
        ax.set_ylabel(f"{name}-2")
        ax.set_title(name, loc="left")

    cl_handles = [Line2D([], [], color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                         marker="o",
                         ls="", markersize=9, label=f"кластер {c + 1}")
                  for c in cl_ids]
    th_handles = [Line2D([], [], color="#8c8b86",
                         marker=theme_style(themes, t)[1], ls="",
                         markersize=8, label=t) for t in themes]
    fig.legend(handles=cl_handles + th_handles, loc="lower center",
               ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    fig.tight_layout(rect=[0, 0.12, 1, 0.93])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Загрузка результатов кластеризации (если запускался clustering.py)
# --------------------------------------------------------------------------
def load_clustering(src, section):
    path = SCRIPT_DIR.parents[1] / "lab_04" / "code" / "results" / src / f"{section}.json"
    return load_json(path) if path.exists() else None


def clustering_configs(data):
    """Список конфигураций {algo, measure, k, purity, J, assignments}."""
    rows = []
    for algo, by_measure in ((data or {}).get("results") or {}).items():
        for measure, r in by_measure.items():
            k = r.get("optimal_k")
            rows.append({
                "algo": algo, "measure": measure, "k": k,
                "purity": float(r.get("purity", 0.0)),
                "J": (r.get("J_by_k") or {}).get(str(k)),
                "assignments": r.get("assignments") or {},
            })
    return rows


def best_clustering(data):
    rows = clustering_configs(data)
    if not rows:
        return None
    return sorted(rows, key=lambda r: (-r["purity"], r["k"] or 0))[0]


# --------------------------------------------------------------------------
# Сравнительные рисунки по всем нейросетям
# --------------------------------------------------------------------------
def save_compare_quality(plt, path, store, sources):
    methods = ["original", "pca", "addel", "umap"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    n = len(sources)
    width = 0.8 / max(n, 1)
    for ax, section in zip(axes.ravel(), SECTIONS):
        for j, src in enumerate(sources):
            it = store.get((src, section))
            if not it:
                continue
            vals = []
            for m in methods:
                q = it["quality"].get(m)
                vals.append(q["knn_loo_accuracy"] if q else 0.0)
            xs = np.arange(len(methods)) + (j - (n - 1) / 2) * width
            ax.bar(xs, vals, width * 0.86, color=PALETTE[j % len(PALETTE)],
                   label=src)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_NAMES[m] for m in methods], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_title(SECTION_NAMES[section].capitalize(), loc="left")
        ax.set_ylabel("точность 1-NN (LOO)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Качество пространств признаков по методам и нейросетям",
                 fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.legend(handles, labels, loc="lower center", ncol=n,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_compare_clustering(plt, path, clustering, sources):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_COLORS)
    configs = [(a, m) for a in ALGO_NAMES for m in MEASURE_NAMES]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, section in zip(axes.ravel(), SECTIONS):
        mat = np.full((len(configs), len(sources)), np.nan)
        ks = [[None] * len(sources) for _ in configs]
        for j, src in enumerate(sources):
            for row in clustering_configs(clustering.get((src, section))):
                key = (row["algo"], row["measure"])
                if key in configs:
                    mat[configs.index(key), j] = row["purity"]
                    ks[configs.index(key)][j] = row["k"]
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if np.isnan(mat[i, j]):
                    continue
                color = "white" if mat[i, j] > 0.55 else INK
                ax.text(j, i, f"{mat[i, j]:.2f}\nk={ks[i][j]}", ha="center",
                        va="center", fontsize=8.5, color=color)
        ax.set_xticks(range(len(sources)))
        ax.set_xticklabels(sources, fontsize=8.5)
        ax.set_yticks(range(len(configs)))
        ax.set_yticklabels([f"{ALGO_NAMES[a]}, {MEASURE_NAMES[m]}"
                            for a, m in configs], fontsize=8.5)
        ax.set_title(SECTION_NAMES[section].capitalize(), loc="left")
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("Чистота кластеризации (purity) и выбранное k",
                 fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Таблицы (CSV для Excel/Word и Markdown для отчёта)
# --------------------------------------------------------------------------
def write_csv(path: Path, header, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(rows)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def build_tables(store, clustering, sources, out_dir: Path):
    tdir = out_dir / "tables"
    md = ["# Таблицы для отчёта\n"]

    # 1. Качество пространств
    rows, pivot = [], []
    for section in SECTIONS:
        for m in ("original", "pca", "addel", "umap"):
            line = [SECTION_NAMES[section], METHOD_NAMES[m]]
            for src in sources:
                it = store.get((src, section))
                q = it["quality"].get(m) if it else None
                if q:
                    rows.append([src, section, it["n_docs"], it["n_features"],
                                 METHOD_NAMES[m],
                                 fmt(q["knn_loo_accuracy"], 4),
                                 fmt(q.get("silhouette"), 4)])
                line.append(
                    f"{fmt(q['knn_loo_accuracy'])} / {fmt(q.get('silhouette'))}"
                    if q else "-")
            pivot.append(line)
    write_csv(tdir / "quality.csv",
              ["нейросеть", "раздел", "документов", "признаков", "метод",
               "точность 1-NN", "силуэт"], rows)
    md += ["## 1. Качество пространств (точность 1-NN / силуэт)\n",
           md_table(["Раздел", "Метод"] + sources, pivot), ""]

    # 2. Дисперсия PCA
    rows, pivot = [], []
    for section in SECTIONS:
        for src in sources:
            it = store.get((src, section))
            if not it:
                continue
            ev = list(it["pca_evr"])
            cum = np.cumsum(ev)
            n90 = int(np.searchsorted(cum, 0.9) + 1) if cum[-1] >= 0.9 else None
            pcs = [f"{v * 100:.2f}" for v in ev] + [""] * (10 - len(ev))
            rows.append([src, section] + pcs +
                        [f"{cum[min(2, len(cum) - 1)] * 100:.2f}",
                         f"{cum[min(4, len(cum) - 1)] * 100:.2f}",
                         f"{cum[-1] * 100:.2f}", n90 if n90 else "-"])
            pivot.append([SECTION_NAMES[section], src,
                          f"{ev[0] * 100:.1f}",
                          f"{cum[min(2, len(cum) - 1)] * 100:.1f}",
                          f"{cum[-1] * 100:.1f}", n90 if n90 else "-"])
    write_csv(tdir / "pca_variance.csv",
              ["нейросеть", "раздел"] + [f"PC{i}, %" for i in range(1, 11)] +
              ["накоплено PC1-3, %", "накоплено PC1-5, %",
               "накоплено всего, %", "компонент до 90%"], rows)
    md += ["## 2. Дисперсия, объяснённая главными компонентами (%)\n",
           md_table(["Раздел", "Нейросеть", "PC1", "PC1-3", "Все компоненты",
                     "Компонент до 90%"], pivot), ""]

    # 3. Признаки AdDel
    rows = []
    for section in SECTIONS:
        for src in sources:
            it = store.get((src, section))
            if it:
                for rank, feat in enumerate(it["addel_features"], 1):
                    rows.append([src, section, rank, feat])
    write_csv(tdir / "addel_features.csv",
              ["нейросеть", "раздел", "ранг", "признак"], rows)
    top = []
    for section in SECTIONS:
        line = [SECTION_NAMES[section]]
        for src in sources:
            it = store.get((src, section))
            line.append(", ".join(it["addel_features"][:5]) if it else "-")
        top.append(line)
    md += ["## 3. Первые 5 признаков, выбранных AdDel\n",
           md_table(["Раздел"] + sources, top), ""]

    # 4. Кластеризация
    rows, pivot = [], []
    for section in SECTIONS:
        for algo in ALGO_NAMES:
            for measure in MEASURE_NAMES:
                line = [SECTION_NAMES[section], ALGO_NAMES[algo],
                        MEASURE_NAMES[measure]]
                for src in sources:
                    found = [r for r in clustering_configs(
                        clustering.get((src, section)))
                        if r["algo"] == algo and r["measure"] == measure]
                    if found:
                        r = found[0]
                        rows.append([src, section, ALGO_NAMES[algo],
                                     MEASURE_NAMES[measure], r["k"],
                                     fmt(r["purity"], 4), fmt(r["J"], 4)])
                        line.append(f"k={r['k']} / {r['purity']:.2f}")
                    else:
                        line.append("-")
                pivot.append(line)
    if rows:
        write_csv(tdir / "clustering.csv",
                  ["нейросеть", "раздел", "алгоритм", "мера близости",
                   "оптимальное k", "чистота (purity)", "J при оптимальном k"],
                  rows)
        md += ["## 4. Кластеризация: оптимальное k / чистота\n",
               md_table(["Раздел", "Алгоритм", "Мера"] + sources, pivot), ""]
    else:
        md += ["## 4. Кластеризация\n",
               "Результаты кластеризации не найдены (папка clustering/).\n"]

    path = tdir / "tables.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(md), encoding="utf-8")


def build_report(store, sources, out_dir: Path):
    """Сводные рисунки и таблицы по всем нейросетям."""
    sources = [s for s in sources if any((s, sec) in store for sec in SECTIONS)]
    if not sources:
        return
    clustering = {(s, sec): load_clustering(s, sec)
                  for s in sources for sec in SECTIONS}
    build_tables(store, clustering, sources, out_dir)
    plt = get_plt()
    if plt is None:
        print("matplotlib не найден: сводные графики пропущены "
              "(pip install matplotlib)")
        return
    save_compare_quality(plt, out_dir / "_compare_quality.png", store, sources)
    if any(v for v in clustering.values()):
        save_compare_clustering(plt, out_dir / "_compare_clustering.png",
                                clustering, sources)
    print(f"Таблицы и сводные графики: {out_dir}")


# ==========================================================================
# Обработка
# ==========================================================================
def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)  # создаём папку, если нет
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def process_section(src, section, docs_all, clusters_all, src_out,
                    store=None):
    docs, clusters, X, Xc, keys = build_matrices(docs_all, clusters_all,
                                                 section)
    if len(docs) < 4 or not keys:
        print(f"  [{section}] недостаточно данных")
        return None

    labels = np.array([d["theme"] for d in docs])
    doc_themes = [d["theme"] for d in docs]
    cl_themes = [c["theme"] for c in clusters]

    result = {
        "source": src,
        "section": section,
        "n_documents": len(docs),
        "n_clusters": len(clusters),
        "n_features_original": len(keys),
        "normalization": "относительная частота (частота / сумма по вектору)",
        "documents": [{"theme": d["theme"], "file": d["file"]} for d in docs],
        "clusters": [{"theme": c["theme"], "file": c["file"]}
                     for c in clusters],
    }
    baseline = quality(X, labels)
    result["original_space_quality"] = baseline

    pca_res, pca_xy, pca_xyc = run_pca(X, Xc, keys, labels)
    result["pca"] = pca_res
    addel_res, _, _ = run_addel(X, Xc, keys, labels)
    if addel_res:
        result["addel"] = addel_res
    umap_res, umap_xy, umap_xyc = run_umap(X, Xc, labels)
    if umap_res:
        result["umap"] = umap_res

    write_json(src_out / f"{section}.json", result)

    # --- данные для графиков и таблиц ---
    item = {
        "n_docs": len(docs), "n_features": len(keys),
        "themes": sorted(set(doc_themes)),
        "doc_themes": doc_themes, "cl_themes": cl_themes,
        "doc_files": [d["file"] for d in docs],
        "pca_xy": pca_xy, "pca_xyc": pca_xyc,
        "pca_evr": pca_res["explained_variance_ratio"],
        "umap_xy": umap_xy, "umap_xyc": umap_xyc,
        "addel_hist": addel_res["history"] if addel_res else [],
        "addel_n": addel_res["n_features_selected"] if addel_res else 0,
        "addel_features": addel_res["selected_features"] if addel_res else [],
        "quality": {
            "original": baseline, "pca": pca_res["quality"],
            "addel": addel_res["quality"] if addel_res else None,
            "umap": umap_res["quality"] if umap_res else None,
        },
    }
    if store is not None:
        store[(src, section)] = item

    plt = get_plt()
    if plt is not None:
        save_overview(plt, src_out / f"{section}_overview.png", src, section,
                      item)
        best = best_clustering(load_clustering(src, section))
        if best:
            save_cluster_view(plt, src_out / f"{section}_clusters.png", src,
                              section, item, best)

    q = lambda r: (r["quality"]["knn_loo_accuracy"] if r else None)
    print(f"  [{section}] docs={len(docs)}, clusters={len(clusters)}, "
          f"features={len(keys)} | 1-NN: исходное="
          f"{baseline['knn_loo_accuracy']:.2f}, PCA={q(pca_res):.2f}, "
          f"AdDel={q(addel_res) if addel_res else '-'}, "
          f"UMAP={q(umap_res) if umap_res else '-'}")

    return {
        "n_documents": len(docs),
        "n_features_original": len(keys),
        "pca_cumulative_variance": pca_res["cumulative_variance"][-1],
        "original": baseline,
        "pca": pca_res["quality"],
        "addel": addel_res["quality"] if addel_res else None,
        "umap": umap_res["quality"] if umap_res else None,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    store = {}

    for src in SOURCES:
        src_dir = SCRIPT_DIR.parents[1] / "lab_01" / "code" / src / RESULTS_SUBDIR
        if not src_dir.exists():
            print(f"[!] Нет папки: {src_dir}")
            continue

        print(f"\n=== {src} ===")
        docs, clusters = collect_source(src_dir)
        src_out = OUT_DIR / src
        summary[src] = {}
        for section in SECTIONS:
            try:
                info = process_section(src, section, docs, clusters, src_out,
                                       store)
            except Exception as e:
                print(f"  [{section}] ошибка: {e}")
                info = None
            if info:
                summary[src][section] = info

    write_json(OUT_DIR / "_summary.json", summary)
    build_report(store, SOURCES, OUT_DIR)
    print(f"\nГотово: {OUT_DIR}")


if __name__ == "__main__":
    main()
