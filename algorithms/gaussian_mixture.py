import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture


def run_gaussian_mixture(
    data_path="datasets/student_scores.csv",
    n_components=2,
    covariance_type="full",
    random_state=42,
    save_plot=True,
):
    df = pd.read_csv(data_path)
    X = df[["Maths", "C++ Programming"]]

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
    )
    df["Cluster"] = gmm.fit_predict(X)
    probs = gmm.predict_proba(X)

    for c_idx in range(n_components):
        df[f"Prob_C{c_idx}"] = probs[:, c_idx].round(3)

    print(f"=== Gaussian Mixture Model (n_components={n_components}, covariance_type='{covariance_type}') ===")
    print(df)
    print("\nComponent Means (Maths, C++):")
    print(gmm.means_)

    plt.figure(figsize=(7, 5))
    plt.scatter(
        X["Maths"],
        X["C++ Programming"],
        c=df["Cluster"],
        cmap="viridis",
        s=100,
        label="Students",
    )
    plt.scatter(
        gmm.means_[:, 0],
        gmm.means_[:, 1],
        marker="*",
        color="gold",
        edgecolors="black",
        s=280,
        label="GMM Means",
    )

    for idx, row in df.iterrows():
        max_prob = max(row[f"Prob_C{c}"] for c in range(n_components))
        plt.annotate(
            f"S{idx + 1} ({max_prob:.2f})",
            (row["Maths"] + 1.2, row["C++ Programming"] + 1.2),
            fontsize=8,
        )

    plt.xlabel("Maths Score")
    plt.ylabel("C++ Programming Score")
    plt.title("Gaussian Mixture Model (Soft Clustering)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    if save_plot:
        os.makedirs("results", exist_ok=True)
        out_path = "results/gaussian_mixture_plot.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nPlot saved to {out_path}")

    plt.show()
    return df, gmm


if __name__ == "__main__":
    run_gaussian_mixture()
