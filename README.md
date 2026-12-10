# ML-Clustering-Algorithms

Group machine learning clustering project comparing **K-Means** (baseline), **K-Medoids (PAM)**, **Agglomerative Clustering**, **Gaussian Mixture Models (GMM)**, **DBSCAN**, **HDBSCAN**, and **Graph-Based (Spectral) Clustering** on student scores (`Maths` and `C++ Programming` in `datasets/student_scores.csv`).

## Project Structure

- `datasets/student_scores.csv` — Student scores dataset (`Maths`, `C++ Programming`)
- `algorithms/` — Clustering implementations and individual plots
- `visualizations/comparison.py` — Multi-algorithm comparison plot and Silhouette / Davies-Bouldin evaluation
- `main.py` — Command-line runner for all algorithms or a single algorithm
- `results/` — Generated plots
- `requirements.txt` — Core Python packages

## Setup and Run (PowerShell)

Activate the virtual environment and install dependencies:

    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

Run all algorithms and comparison metrics:

    python main.py

Run a single algorithm (`kmeans`, `kmedoids`, `agglomerative`, `gmm`, `dbscan`, `hdbscan`, or `spectral`):

    python main.py --algo kmeans
