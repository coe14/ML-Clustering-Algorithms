import argparse
from visualizations.comparison import run_comparison
from algorithms.kmeans import run_kmeans
from algorithms.kmedoids import run_kmedoids
from algorithms.agglomerative import run_agglomerative
from algorithms.gaussian_mixture import run_gaussian_mixture
from algorithms.dbscan import run_dbscan
from algorithms.hdbscan import run_hdbscan
from algorithms.graph_based import run_graph_based


def main():
    parser = argparse.ArgumentParser(
        description="Run ML Clustering Algorithms on student scores."
    )
    parser.add_argument(
        "--algo",
        choices=[
            "all",
            "kmeans",
            "kmedoids",
            "agglomerative",
            "gmm",
            "dbscan",
            "hdbscan",
            "spectral",
        ],
        default="all",
        help="Choose which algorithm to run (default: 'all' for full comparison).",
    )
    args = parser.parse_args()

    runners = {
        "kmeans": run_kmeans,
        "kmedoids": run_kmedoids,
        "agglomerative": run_agglomerative,
        "gmm": run_gaussian_mixture,
        "dbscan": run_dbscan,
        "hdbscan": run_hdbscan,
        "spectral": run_graph_based,
        "all": run_comparison,
    }

    runners[args.algo]()


if __name__ == "__main__":
    main()
