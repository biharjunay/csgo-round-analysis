# CS:GO Round Analysis

Machine learning experiments for CS:GO round snapshots, covering round-winner classification and unsupervised clustering.

## Project files

- `csgo_classification_clustering_visualized.ipynb` — end-to-end notebook with EDA, outlier analysis, model comparison, classification evaluation, clustering model selection, and cluster profiling.
- `data/csgo_round_snapshots.csv.gz` — compressed dataset (to be added).

## Run

1. Install the notebook dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`.
2. Place the dataset at `data/csgo_round_snapshots.csv.gz`.
3. Open the notebook and run the cells in order.

The notebook has been syntax- and structure-validated, but has not yet been executed end-to-end. Treat its reported metrics as outputs to generate locally, not precomputed results.

## Dataset

The dataset is a compressed CSV of CS:GO round snapshots. Review the dataset's original license and attribution requirements before redistribution.