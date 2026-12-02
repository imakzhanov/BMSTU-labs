import numpy as np
import json
from pathlib import Path
import sys

# Попытка импорта matplotlib для графиков
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

SOURCES = ["deepseek", "gigachat", "Korolev_K5", "Qwen_3.7_Plus"]
SECTIONS = ["word_forms", "lemmas", "ngrams", "dependencies"]

# Определение базового пути проекта
BASE_DIR = Path(__file__).resolve().parent

def get_distance(X, centroids, measure):
    """
    Вычисление расстояний от каждой точки X до центроидов.
    Возвращает матрицу (n_samples, n_clusters).
    """
    n_samples = X.shape[0]
    n_clusters = centroids.shape[0]
    dist_matrix = np.zeros((n_samples, n_clusters))

    for i in range(n_clusters):
        c = centroids[i]
        if measure == 'metric':
            # Евклидово: sqrt(sum((x-y)^2))
            dist_matrix[:, i] = np.linalg.norm(X - c, axis=1)
        
        elif measure == 'correlation':
            # Корреляция Пирсона: 1 - r
            X_mean = np.mean(X, axis=1, keepdims=True)
            X_std = np.std(X, axis=1, keepdims=True)
            c_mean = np.mean(c)
            c_std = np.std(c)
            
            denom = X_std * c_std
            r = np.zeros(n_samples)
            mask = (denom.flatten() > 1e-12)
            if np.any(mask):
                num = np.sum((X[mask] - X_mean[mask]) * (c - c_mean), axis=1)
                r[mask] = num / (X.shape[1] * denom.flatten()[mask])
            dist_matrix[:, i] = 1.0 - r
            
        elif measure == 'associative':
            # Взвешенный Жаккар: 1 - sum(min(x,y))/sum(max(x,y))
            mins = np.sum(np.minimum(X, c), axis=1)
            maxs = np.sum(np.maximum(X, c), axis=1)
            s = np.zeros(n_samples)
            mask = (maxs > 1e-12)
            s[mask] = mins[mask] / maxs[mask]
            dist_matrix[:, i] = 1.0 - s
            
    return dist_matrix

def find_optimal_k(k_range, J_values):
    """Поиск оптимального k методом максимального расстояния от прямой (Kneedle-like)"""
    k_norm = (np.array(k_range) - min(k_range)) / (max(k_range) - min(k_range))
    J_norm = (np.array(J_values) - min(J_values)) / (max(J_values) - min(J_values) + 1e-12)
    
    p1 = np.array([k_norm[0], J_norm[0]])
    p2 = np.array([k_norm[-1], J_norm[-1]])
    
    max_dist = -1
    opt_k = k_range[0]
    
    for i in range(len(k_norm)):
        p = np.array([k_norm[i], J_norm[i]])
        d1 = p2 - p1
        d2 = p1 - p
        dist = abs(d1[0] * d2[1] - d1[1] * d2[0]) / np.linalg.norm(d1)
        if dist > max_dist:
            max_dist = dist
            opt_k = k_range[i]
    return opt_k

def run_kmeans(X, k, measure):
    """Реализация k-means с 10 случайными стартами"""
    best_J = float('inf')
    best_labels = None
    
    for seed in range(10):
        np.random.seed(42 + seed)
        idx = np.random.choice(X.shape[0], k, replace=False)
        centroids = X[idx].copy()
        
        labels = np.zeros(X.shape[0], dtype=int)
        for iter_count in range(100):
            dists = get_distance(X, centroids, measure)
            new_labels = np.argmin(dists, axis=1)
            
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            
            for i in range(k):
                cluster_pts = X[labels == i]
                if len(cluster_pts) > 0:
                    centroids[i] = np.mean(cluster_pts, axis=0)
                else:
                    all_dists = get_distance(X, centroids, measure)
                    max_d_idx = np.argmax(np.min(all_dists, axis=1))
                    centroids[i] = X[max_d_idx]
        
        final_dists = get_distance(X, centroids, measure)
        current_J = np.sum(np.min(final_dists, axis=1))
        
        if current_J < best_J:
            best_J = current_J
            best_labels = labels
            
    return best_labels, best_J

def run_cmeans(X, k, measure, m=2):
    """Реализация c-means (Fuzzy C-Means)"""
    np.random.seed(42)
    n_samples = X.shape[0]
    U = np.random.rand(n_samples, k)
    U = U / np.sum(U, axis=1, keepdims=True)
    
    for iter_count in range(100):
        Um = U**m
        denom = np.sum(Um, axis=0)
        centroids = (Um.T @ X) / denom[:, None]
        
        dists = get_distance(X, centroids, measure)
        dists = np.maximum(dists, 1e-12)
        
        inv_dists = 1.0 / (dists** (2/(m-1)))
        new_U = inv_dists / np.sum(inv_dists, axis=1, keepdims=True)
        
        actual_dists = get_distance(X, centroids, measure)
        for i in range(n_samples):
            min_val = np.min(actual_dists[i])
            if min_val < 1e-12:
                new_U[i, :] = 0
                new_U[i, np.argmin(actual_dists[i])] = 1
                
        if np.max(np.abs(new_U - U)) < 1e-5:
            break
        U = new_U
        
    final_dists = get_distance(X, centroids, measure)
    J = np.sum((U**m) * (final_dists**2))
    labels = np.argmax(U, axis=1)
    
    return labels, J, U

def calculate_purity(labels, themes):
    """Расчет чистоты кластеризации"""
    unique_labels = np.unique(labels)
    total_correct = 0
    for label in unique_labels:
        cluster_themes = [themes[i] for i, l in enumerate(labels) if l == label]
        if not cluster_themes: continue
        most_freq_theme_count = max([cluster_themes.count(t) for t in set(cluster_themes)])
        total_correct += most_freq_theme_count
    return total_correct / len(labels)

CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                  "#008300", "#4a3aa7", "#e34948", "#6b6a66", "#a0522d"]
THEME_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
def pca_2d(X):
    """Проекция на 2 главные компоненты через SVD (без sklearn)."""
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T
def plot_clusters(xy, labels, themes, title, path, membership=None):
    """Точки в 2D: цвет = найденный кластер, форма маркера = истинная тема."""
    from matplotlib.lines import Line2D
    labels = np.asarray(labels)
    uniq_themes = sorted(set(themes))
    fig, ax = plt.subplots(figsize=(9, 7))
    for i in range(len(labels)):
        c = CLUSTER_COLORS[int(labels[i]) % len(CLUSTER_COLORS)]
        m = THEME_MARKERS[uniq_themes.index(themes[i]) % len(THEME_MARKERS)]
        alpha = 0.9
        if membership is not None:
            alpha = 0.35 + 0.65 * float(np.max(membership[i]))
        ax.scatter(xy[i, 0], xy[i, 1], c=c, marker=m, s=90,
                   edgecolors="white", linewidths=0.8, alpha=alpha)
    for l in np.unique(labels):
        pts = xy[labels == l]
        ax.scatter(pts[:, 0].mean(), pts[:, 1].mean(),
                   c=CLUSTER_COLORS[int(l) % len(CLUSTER_COLORS)],
                   marker="*", s=420, edgecolors="black", linewidths=1.2, zorder=5)
    h1 = [Line2D([0], [0], marker="o", color="w",
                 markerfacecolor=CLUSTER_COLORS[int(l) % len(CLUSTER_COLORS)],
                 markersize=10, label=f"кластер {int(l)}") for l in np.unique(labels)]
    h2 = [Line2D([0], [0], marker=THEME_MARKERS[j % len(THEME_MARKERS)], color="w",
                 markerfacecolor="#888888", markersize=10, label=t)
          for j, t in enumerate(uniq_themes)]
    ax.legend(handles=h1 + h2, loc="center left", bbox_to_anchor=(1.01, 0.5),
              fontsize=8, frameon=False)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

def load_data(model_name, section):
    """Загрузка документов из папок тем"""
    model_dir = BASE_DIR.parents[1] / "lab_01" / "code" / model_name / "results"
    if not model_dir.exists():
        print(f"Папка {model_dir} не найдена.")
        return None, None, None
    
    docs_data = []
    docs_names = []
    docs_themes = []
    
    for theme_dir in model_dir.iterdir():
        if not theme_dir.is_dir(): continue
        theme_name = theme_dir.name
        for file in theme_dir.glob("*.json"):
            if file.stem.lower() == theme_name.lower():
                continue
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if section in data and "vector" in data[section]:
                        docs_data.append(data[section]["vector"])
                        docs_names.append(file.name)
                        docs_themes.append(theme_name)
            except Exception:
                continue
                
    if not docs_data:
        return None, None, None
        
    all_features = sorted(list(set().union(*(d.keys() for d in docs_data))))
    feature_index = {feat: i for i, feat in enumerate(all_features)}
    X = np.zeros((len(docs_data), len(all_features)))
    
    for i, d in enumerate(docs_data):
        for feat, val in d.items():
            X[i, feature_index[feat]] = val
        row_sum = np.sum(X[i])
        if row_sum > 0:
            X[i] /= row_sum
            
    return X, all_features, (docs_names, docs_themes)

def main():
    summary = {}
    
    for model in SOURCES:
        model_out_dir = BASE_DIR / "results" / model
        model_out_dir.mkdir(parents=True, exist_ok=True)
        
        for section in SECTIONS:
            X, features, meta = load_data(model, section)
            if X is None: continue
            
            docs_names, docs_themes = meta
            n_docs, n_feats = X.shape
            xy = pca_2d(X)
            k_range = list(range(2, 11))
            
            res_section = {
                "section": section, "n_documents": n_docs, "n_features": n_feats,
                "k_range": k_range, "results": {"kmeans": {}, "cmeans": {}}
            }
            
            for algo in ["kmeans", "cmeans"]:
                for measure in ["metric", "correlation", "associative"]:
                    try:
                        J_by_k = {}
                        for k in k_range:
                            if algo == "kmeans":
                                _, J = run_kmeans(X, k, measure)
                            else:
                                _, J, _ = run_cmeans(X, k, measure)
                            J_by_k[str(k)] = float(J)
                        
                        opt_k = find_optimal_k(k_range, list(J_by_k.values()))
                        
                        if algo == "kmeans":
                            labels, _ = run_kmeans(X, opt_k, measure)
                            membership = None
                        else:
                            labels, _, U = run_cmeans(X, opt_k, measure)
                            membership = U
                            
                        purity = calculate_purity(labels, docs_themes)
                        assignments = {name: int(l) for name, l in zip(docs_names, labels)}
                        
                        res_item = {
                            "J_by_k": J_by_k, "optimal_k": opt_k, "purity": float(purity),
                            "assignments": assignments
                        }
                        
                        if algo == "cmeans" and membership is not None:
                            m_dict = {name: [round(float(v), 4) for v in row] 
                                     for name, row in zip(docs_names, membership)}
                            res_item["memberships"] = m_dict
                        
                        res_section["results"][algo][measure] = res_item
                        
                        if HAS_PLOT:
                            plt.figure()
                            plt.plot(k_range, list(J_by_k.values()), marker='o')
                            plt.axvline(x=opt_k, color='r', linestyle='--')
                            plt.title(f"{model}_{section}_{algo}_{measure}")
                            plt.xlabel("k")
                            plt.ylabel("J")
                            plt.savefig(model_out_dir / f"{section}_{algo}_{measure}.png")
                            plt.close()
                            
                            plot_clusters(
                                xy, labels, docs_themes,
                                f"{model} | {section} | {algo} | {measure} | k={opt_k} | purity={purity:.2f}",
                                model_out_dir / f"{section}_{algo}_{measure}_clusters.png",
                                membership=membership,
                            )
                        
                        print(f"{model} | {section} | {algo} | {measure} | k={opt_k} | purity={purity:.4f}")
                        
                        if model not in summary: summary[model] = {}
                        if section not in summary[model]: summary[model][section] = {}
                        if algo not in summary[model][section]: summary[model][section][algo] = {}
                        summary[model][section][algo][measure] = {"optimal_k": opt_k, "purity": purity}
                        
                    except Exception as e:
                        print(f"Ошибка в {model}/{section}/{algo}/{measure}: {e}")

            with open(model_out_dir / f"{section}.json", 'w', encoding='utf-8') as f:
                json.dump(res_section, f, ensure_ascii=False, indent=2)
                
    with open(BASE_DIR / "results" / "_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()