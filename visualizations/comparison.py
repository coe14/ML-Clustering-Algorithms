import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, davies_bouldin_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from algorithms.kmeans import run_kmeans
from algorithms.kmedoids import run_kmedoids
from algorithms.agglomerative import run_agglomerative
from algorithms.gaussian_mixture import run_gaussian_mixture
from algorithms.dbscan import run_dbscan
from algorithms.hdbscan import run_hdbscan
from algorithms.graph_based import run_graph_based


def evaluate_labels(X, labels):
    unique_clusters = set(labels) - {-1}
    if len(unique_clusters) < 2 or len(set(labels)) < 2:
        return None, None
    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    return round(float(sil), 4), round(float(db), 4)


def run_comparison(data_path="datasets/student_scores.csv", save_plot=True):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    runners = [
        ("K-Means (Baseline)", lambda: run_kmeans(data_path, save_plot=False)[0]["Cluster"]),
        ("K-Medoids (PAM)", lambda: run_kmedoids(data_path, save_plot=False)[0]["Cluster"]),
        ("Agglomerative", lambda: run_agglomerative(data_path, save_plot=False)[0]["Cluster"]),
        ("Gaussian Mixture", lambda: run_gaussian_mixture(data_path, save_plot=False)[0]["Cluster"]),
        ("DBSCAN", lambda: run_dbscan(data_path, save_plot=False)[0]["Cluster"]),
        ("HDBSCAN", lambda: run_hdbscan(data_path, save_plot=False)[0]["Cluster"]),
        ("Spectral (Graph)", lambda: run_graph_based(data_path, save_plot=False)[0]["Cluster"]),
    ]

    results = {}
    metrics_rows = []

    for name, get_labels in runners:
        labels = get_labels()
        results[name] = labels
        sil, db = evaluate_labels(X, labels)
        n_found = len(set(labels) - {-1})
        n_noise = int((labels == -1).sum())
        metrics_rows.append({
            "Algorithm": name,
            "Clusters": n_found,
            "Noise_Pts": n_noise,
            "Silhouette": sil if sil is not None else "N/A",
            "Davies_Bouldin": db if db is not None else "N/A",
        })

    metrics_df = pd.DataFrame(metrics_rows)
    print("\n=== Clustering Evaluation Summary ===")
    print(metrics_df.to_string(index=False))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes_flat = axes.flatten()

    for idx, (name, labels) in enumerate(results.items()):
        ax = axes_flat[idx]
        noise_mask = labels == -1
        clustered = X[~noise_mask]
        clustered_labels = labels[~noise_mask]

        if not clustered.empty:
            ax.scatter(
                clustered["Maths"],
                clustered["C++ Programming"],
                c=clustered_labels,
                cmap="viridis",
                s=75,
            )
        if noise_mask.any():
            noise_pts = X[noise_mask]
            ax.scatter(
                noise_pts["Maths"],
                noise_pts["C++ Programming"],
                marker="x",
                color="red",
                s=110,
                linewidths=2,
            )

        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Maths")
        ax.set_ylabel("C++")
        ax.grid(True, linestyle="--", alpha=0.4)

    # Hide the unused 8th subplot slot cleanly
    axes_flat[-1].axis("off")
    plt.suptitle("Comparison of Clustering Algorithms on Student Scores", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_plot:
        os.makedirs("results", exist_ok=True)
        out_path = "results/all_algorithms_comparison.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nComparison grid saved to {out_path}")

    plt.show()
    return metrics_df


if __name__ == "__main__":
    run_comparison()
