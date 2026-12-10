import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def fit_kmedoids_pam(X, n_clusters=2, random_state=42, max_iter=100):
    rng = np.random.default_rng(random_state)
    points = X.to_numpy(dtype=float)
    n_samples = len(points)

    # Pairwise Euclidean distance matrix between all students
    dist_matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)

    # Pick initial medoid indices from actual student rows
    medoid_indices = rng.choice(n_samples, size=n_clusters, replace=False)

    for _ in range(max_iter):
        labels = np.argmin(dist_matrix[:, medoid_indices], axis=1)
        current_cost = sum(
            dist_matrix[i, medoid_indices[labels[i]]] for i in range(n_samples)
        )

        improved = False
        for k_idx in range(n_clusters):
            cluster_members = np.where(labels == k_idx)[0]
            for candidate in cluster_members:
                if candidate in medoid_indices:
                    continue
                trial_medoids = medoid_indices.copy()
                trial_medoids[k_idx] = candidate
                trial_labels = np.argmin(dist_matrix[:, trial_medoids], axis=1)
                trial_cost = sum(
                    dist_matrix[i, trial_medoids[trial_labels[i]]]
                    for i in range(n_samples)
                )
                if trial_cost < current_cost:
                    medoid_indices = trial_medoids
                    current_cost = trial_cost
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    final_labels = np.argmin(dist_matrix[:, medoid_indices], axis=1)
    return final_labels, medoid_indices, points[medoid_indices]


def run_kmedoids(data_path="datasets/student_scores.csv", save_plot=True):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    labels, medoid_indices, medoids = fit_kmedoids_pam(X, n_clusters=2, random_state=42)
    df["Cluster"] = labels

    print("=== K-Medoids (PAM) Clustering Results ===")
    print(df)
    print("\nMedoid Row Indices:", medoid_indices)
    print("Medoid Coordinates (Actual Student Scores - Maths, C++):")
    print(medoids)

    plt.figure(figsize=(7, 5))
    plt.scatter(
        X["Maths"],
        X["C++ Programming"],
        c=df["Cluster"],
        cmap="viridis",
        s=100,
        label="Students"
    )
    plt.scatter(
        medoids[:, 0],
        medoids[:, 1],
        marker="D",
        color="darkorange",
        edgecolors="black",
        s=180,
        label="Medoids (Real Student)"
    )

    plt.xlabel("Maths Score")
    plt.ylabel("C++ Programming Score")
    plt.title("K-Medoids Clustering (PAM)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    if save_plot:
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/kmedoids_plot.png", dpi=300, bbox_inches="tight")
        print("\nPlot saved to results/kmedoids_plot.png")

    plt.show()
    return df, medoids


if __name__ == "__main__":
    run_kmedoids()
