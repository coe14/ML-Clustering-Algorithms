import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def run_kmeans(data_path="datasets/student_scores.csv", save_plot=True):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    kmeans = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    df["Cluster"] = kmeans.fit_predict(X)

    print("=== K-Means Clustering Results ===")
    print(df)
    print("\nCluster Centroids (Maths, C++):")
    print(kmeans.cluster_centers_)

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
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        marker="X",
        color="red",
        s=250,
        label="Centroids"
    )

    plt.xlabel("Maths Score")
    plt.ylabel("C++ Programming Score")
    plt.title("K-Means Clustering (Baseline)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    if save_plot:
        os.makedirs("results", exist_ok=True)
        plt.savefig("results/kmeans_plot.png", dpi=300, bbox_inches="tight")
        print("\nPlot saved to results/kmeans_plot.png")

    plt.show()
    return df, kmeans


if __name__ == "__main__":
    run_kmeans()
