import os
import pandas as pd
import matplotlib.pyplot as plt

try:
    from hdbscan import HDBSCAN as _HDBSCAN
    _BACKEND = "hdbscan"
except ImportError:
    from sklearn.cluster import Hdbscan as _HDBSCAN
    _BACKEND = "sklearn.cluster.Hdbscan"


def run_hdbscan(
    data_path="datasets/student_scores.csv",
    min_cluster_size=2,
    min_samples=1,
    save_plot=True,
):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    model = _HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    df["Cluster"] = model.fit_predict(X)
    df["Point_Type"] = df["Cluster"].apply(
        lambda c: "Noise (-1)" if c == -1 else f"Cluster {c}"
    )

    print(
        f"=== HDBSCAN Clustering (backend={_BACKEND}, "
        f"min_cluster_size={min_cluster_size}, min_samples={min_samples}) ==="
    )
    print(df)

    plt.figure(figsize=(7, 5))
    noise_mask = df["Cluster"] == -1
    clustered_df = df[~noise_mask]

    if not clustered_df.empty:
        plt.scatter(
            clustered_df["Maths"],
            clustered_df["C++ Programming"],
            c=clustered_df["Cluster"],
            cmap="viridis",
            s=100,
            label="Clustered Students",
        )

    if noise_mask.any():
        noise_df = df[noise_mask]
        plt.scatter(
            noise_df["Maths"],
            noise_df["C++ Programming"],
            marker="x",
            color="red",
            s=140,
            linewidths=2.5,
            label="Noise (-1)",
        )

    for idx, row in df.iterrows():
        plt.annotate(
            f"S{idx + 1} ({row['Cluster']})",
            (row["Maths"] + 1.2, row["C++ Programming"] + 1.2),
            fontsize=8,
        )

    plt.xlabel("Maths Score")
    plt.ylabel("C++ Programming Score")
    plt.title(f"HDBSCAN Clustering (min_cluster_size={min_cluster_size})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    if save_plot:
        os.makedirs("results", exist_ok=True)
        out_path = "results/hdbscan_plot.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nPlot saved to {out_path}")

    plt.show()
    return df, model


if __name__ == "__main__":
    run_hdbscan()
