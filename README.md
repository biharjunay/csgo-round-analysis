# CS:GO Round Analysis

Machine learning experiments for CS:GO round snapshots, covering round-winner classification and unsupervised clustering.

## Project files

- `csgo_classification_clustering_visualized.ipynb` — notebook with EDA, three-model classification (Random Forest, KNN, Logistic Regression), association-based feature selection, Isolation Forest outlier removal, Random Forest tree diagram, PCA decision-boundary projections, test-set scatter/error analysis, K-Means, Ward hierarchical clustering, dendrograms, and cluster profiling.
- `csgo_round_snapshots.csv.gz` — compressed dataset.
- `METHODOLOGY.md` — detailed explanation of algorithms, reasons for selection, evaluation metrics, K selection, dendrogram interpretation, limitations, and reporting checklist.

## Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Open the notebook and run all cells in order. Keep the dataset in the same directory as the notebook, or update `DATA_PATH`.

## Methodology highlights

- Classification target: `round_winner` (CT/T); model selection prioritizes macro-F1 and checks balanced accuracy, ROC-AUC, and confusion matrix.
- Classifiers: Random Forest, KNN, and Logistic Regression only; the best model is selected by validation Macro-F1.
- KNN neighbor count is selected with chronological `TimeSeriesSplit` (Accuracy, Macro-F1, ROC-AUC mean ± std); Macro-F1 is the primary selection metric.
- Feature selection: numeric features use absolute point-biserial/Pearson association; categorical features use Cramer's V. Mutual Information is also ranked as a non-linear alternative. Select the explicit association-threshold mode (0.15, no fallback) or Mutual Information top-K mode (default K=20); no automatic top-10 fallback is used.
- Outlier removal: Isolation Forest removes anomalous rows from the training partition and the clustering sample; validation and test rows are preserved.
- Clustering feature groups: Combat State, Economy, and Combined; K-Means evaluates K=2..8.
- K selection compares Elbow/inertia, Silhouette, Davies–Bouldin, Calinski–Harabasz, cluster sizes, and interpretability.
- Hierarchical clustering uses Ward linkage, Agglomerative clustering, a cophenetic correlation, and a bounded cleaned sample (at most 350 observations).
- PCA is used for cluster scatter plots and 2D decision-boundary diagnostics; the latter uses separate visual-only classifiers and does not represent the full-feature model boundary.
- Classification diagnostics include actual-vs-predicted scatter plots (X marks errors), feature-correlation heatmaps, probability distributions, calibration, and correct-vs-misclassified feature distributions.

## Important limitations

The dataset has no `match_id` or `round_id`. Adjacent snapshots may be correlated. The chronological split is not a substitute for group-based validation by match/round, and only supports generalization claims if source row order is meaningful. Random Forest and KNN use deterministic training subsets for computational reasons. Run the notebook to generate current metrics; do not treat unexecuted metric placeholders as results.

## Dataset attribution

Review the dataset's original source, license, and attribution requirements before redistribution.
