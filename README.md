# CS:GO Round Analysis

Machine learning experiments for CS:GO round snapshots, covering round-winner classification and unsupervised clustering.

## Project files

- `csgo_classification_clustering_visualized.ipynb` — notebook with EDA, IQR/Isolation Forest/LOF outlier analysis, classifier diagnostics, PCA decision-boundary projections, test-set scatter/error analysis, K-Means, dendrograms, and cluster profiling.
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
- Classifiers: Dummy, Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, and RBF SVM.
- KNN neighbor count is selected with chronological `TimeSeriesSplit` (Accuracy, Macro-F1, ROC-AUC mean ± std); Macro-F1 is the primary selection metric.
- Outlier inspection: IQR and Isolation Forest. Outliers are not automatically removed.
- Clustering feature groups: Combat State, Economy, and Combined; K-Means evaluates K=2..8.
- K selection compares Elbow/inertia, Silhouette, Davies–Bouldin, Calinski–Harabasz, cluster sizes, and interpretability.
- Hierarchical clustering uses Ward linkage and a bounded dendrogram sample (at most 350 observations).
- PCA is used for cluster scatter plots and 2D decision-boundary diagnostics; the latter uses separate visual-only classifiers and does not represent the full-feature model boundary.
- Classification diagnostics include actual-vs-predicted scatter plots (X marks errors), feature-correlation heatmaps, probability distributions, calibration, and correct-vs-misclassified feature distributions.

## Important limitations

The dataset has no `match_id` or `round_id`. Adjacent snapshots may be correlated. The chronological split is not a substitute for group-based validation by match/round, and only supports generalization claims if source row order is meaningful. The SVM is trained on a deterministic subset for computational reasons. Run the notebook to generate current metrics; do not treat unexecuted metric placeholders as results.

## Dataset attribution

Review the dataset's original source, license, and attribution requirements before redistribution.
