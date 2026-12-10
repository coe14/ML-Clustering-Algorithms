import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering


def run_graph_based(
    data_path="datasets/student_scores.csv",
    n_clusters=2,
    affinity="rbf",
    random_state=42,
    save_plot=True,
):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity=affinity,
        random_state=random_state,
    )
    df["Cluster"] = model.fit_predict(X)

    print(
        f"=== Graph-Based / Spectral Clustering "
        f"(n_clusters={n_clusters}, affinity='{affinity}') ==="
    )
    print(df)

    plt.figure(figsize=(7, 5))
    plt.scatter(
        X["Maths"],
        X["C++ Programming"],
        c=df["Cluster"],
        cmap="viridis",
        s=100,
        label="Students",
    )

    for idx, row in df.iterrows():
        plt.annotate(
            f"S{idx + 1} (C{int(row['Cluster'])})",
            (row["Maths"] + 1.2, row["C++ Programming"] + 1.2),
            fontsize=8,
        )

    plt.xlabel("Maths Score")
    plt.ylabel("C++ Programming Score")
    plt.title(f"Spectral (Graph-Based) Clustering ({affinity.upper()})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    if save_plot:
        os.makedirs("results", exist_ok=True)
        out_path = "results/graph_based_plot.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nPlot saved to {out_path}")

    plt.show()
    return df, model


if __name__ == "__main__":
    run_graph_based()
