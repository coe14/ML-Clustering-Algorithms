import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering


def run_agglomerative(
    data_path="datasets/student_scores.csv",
    n_clusters=2,
    linkage="ward",
    save_plot=True,
):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
    )
    df["Cluster"] = model.fit_predict(X)

    print(f"=== Agglomerative Clustering (linkage='{linkage}', n_clusters={n_clusters}) ===")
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
            fontsize=9,
        )

    plt.xlabel("Maths Score")
    plt.ylabel("C++ Programming Score")
    plt.title(f"Agglomerative Clustering ({linkage.capitalize()} Linkage)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    if save_plot:
        os.makedirs("results", exist_ok=True)
        out_path = "results/agglomerative_plot.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nPlot saved to {out_path}")

    plt.show()
    return df, model


if __name__ == "__main__":
    run_agglomerative()
