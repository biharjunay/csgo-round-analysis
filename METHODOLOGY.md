# CS:GO Round Snapshots — Methodology Guide

This document explains the algorithms, model-selection criteria, and interpretation workflow used by the notebook.

## 1. Problem definition

The dataset contains 122,410 snapshots and 97 columns. The supervised target is `round_winner` (CT or T). The unsupervised task groups snapshots by match state without using `round_winner`.

Important data limitations:
- There is no `match_id` or `round_id`. Adjacent snapshots may belong to the same round and are not guaranteed independent.
- The notebook's chronological 80/20 split is only defensible if source row order is meaningful. It is not a substitute for GroupShuffleSplit/GroupKFold using match or round IDs.
- The observed target distribution is close to balanced (CT 60,004; T 62,406), but always recompute this from the current dataset.
- Training outliers are removed with Isolation Forest; validation/test rows remain untouched. Legitimate rare gameplay states may still be flagged, so inspect the removal report.

## 2. Classification algorithms

Classification learns a mapping from feature vector X to a known label y. This notebook compares exactly three candidates:

| Algorithm | Core idea | Reason to include | Main limitation |
|---|---|---|---|
| Logistic Regression | Linear score transformed to class probability | Fast, interpretable baseline; tests linear separability | Cannot directly capture complex non-linear interactions |
| K-Nearest Neighbors | Predicts from labels of nearby observations | Tests whether similar round states have similar winners | Sensitive to scaling, dimensionality, and inference cost |
| Random Forest | Aggregates randomized decision trees | Captures non-linear interactions and provides feature importance/tree diagrams | Less transparent than a single tree; impurity importance can be biased |

### Feature selection

Feature association is estimated using only the chronological training-fit portion, never validation or test:
- Numeric features: absolute Pearson/point-biserial correlation with binary target CT/T.
- Categorical features: Cramer's V from a contingency table.
- Initial threshold: association >= 0.15. The absolute value is intentional: strong negative relationships are useful predictors and must not be removed.
- Mutual Information is also calculated on the training-fit rows to expose possible non-linear associations; categorical variables are encoded as discrete values for this calculation.
- The active selector is configured explicitly with FEATURE_SELECTION_METHOD: "association" applies the 0.15 threshold with no fallback; "mutual_information" selects the configured MI_TOP_K highest-ranked features (default 20).
- There is no automatic top-10 fallback. If fewer than two features satisfy the chosen rule, execution stops with an actionable message rather than silently admitting weak or zero-association features.
- The complete association and Mutual Information rankings are retained for inspection. The selected feature list is applied consistently to training, validation, and test.

This is univariate screening, not a proof of causal importance. Correlated features may carry redundant information; inspect the selected-feature table and Random Forest importance chart.

### Outlier removal

Isolation Forest is fitted on a small set of core numeric gameplay features from the training partition only. The default contamination is 3%. Flagged training rows are removed before model fitting; validation and test rows are not filtered. This prevents the anomaly detector from learning from future/evaluation rows and keeps the final test distribution representative. A separate Isolation Forest pass removes anomalies from the deterministic clustering sample before K-Means and hierarchical clustering. Review the removed-row percentage: legitimate rare gameplay states can also be flagged.

### Preprocessing and model selection

- Numeric columns: median imputation followed by StandardScaler.
- Categorical columns: most-frequent imputation followed by OneHotEncoder.
- Preprocessing is inside each model Pipeline, so transformations are fitted only on the training fold.
- KNN K is selected using three-fold chronological TimeSeriesSplit on the training-fit subset. Accuracy, Macro-F1, and ROC-AUC are reported with mean and standard deviation. Macro-F1 is the primary K selection metric.
- All three models are evaluated on the same chronological validation rows. **The model with the highest validation Macro-F1 is selected.**
- The untouched test partition is evaluated only after selection. Test inference is capped at 5,000 deterministic rows for a consistent resource budget.

### Metrics and explainability

- Accuracy: fraction of all predictions that are correct.
- Balanced accuracy: average recall across classes.
- Precision, recall, and Macro-F1: class-balanced predictive quality.
- ROC-AUC: discrimination across probability thresholds (positive class T).
- Confusion matrix: reveals CT-to-T and T-to-CT errors.
- Random Forest diagnostics: top feature importances and a depth-limited diagram of one constituent tree. The diagram is illustrative; the forest prediction aggregates all trees.
- PCA decision boundaries are visual-only 2D models, not the original full-feature classifiers' boundaries.

### Resource-aware execution (8 GB RAM)

- Logistic Regression uses the available cleaned training-fit rows.
- Random Forest uses up to 50,000 rows; KNN uses up to 8,000 rows for K selection and fitting.
- Validation/test comparisons use shared deterministic subsets where needed.
- Tuning uses chronological folds, small grids, and n_jobs=1.
- K-Means uses up to 6,000 cleaned snapshots; Silhouette uses a deterministic subset of up to 800 rows. Hierarchical clustering uses at most 350 cleaned observations because linkage is quadratic in sample size.
- Report actual row counts alongside metrics. If the kernel restarts, lower the sample constants in the setup cell.

## 3. Outlier analysis

The notebook uses **Isolation Forest** as the primary multivariate anomaly detector because the selected classifiers include distance-based KNN and a linear Logistic Regression model, both of which can be affected by extreme numeric observations. The detector uses core gameplay-state features (time, health, armor, money, and alive-player counts) after median imputation and standardization.

- The original training partition is split chronologically into an earlier fit pool and a later internal validation set first. The detector is fitted only on the earlier fit pool.
- The default contamination is 3%; flagged fit-pool rows are removed before model fitting. The later validation rows are preserved unchanged.
- Validation and test rows are not filtered. This keeps evaluation on unseen observations and avoids using future data to decide which test rows are valid.
- A separate Isolation Forest pass cleans the deterministic clustering sample before both K-Means and hierarchical clustering.
- The removal count and percentage are displayed. Review these against game mechanics: a rare but legitimate round state can be flagged as anomalous.

Outlier removal is a modeling choice, not a claim that all flagged observations are data errors. If the removal rate is too high or rare game states are important, reduce contamination or compare results with an unfiltered training run.

## 4. Clustering algorithms

Clustering is unsupervised: it groups observations without using `round_winner`.

### K-Means

K-Means assigns each observation to the nearest centroid and repeatedly updates centroids to minimize within-cluster sum of squares (inertia).

Why use it:
- Efficient and scalable for a 20,000-row sample.
- Centroids and cluster profiles are straightforward to summarize.
- Works as a clear baseline for compact, approximately spherical groups.

Limitations:
- K must be selected in advance.
- Sensitive to scaling, outliers, and initialization.
- Favors compact/spherical clusters and can struggle with irregular shapes.
- One-hot encoded sparse categories can change distance geometry; interpret Economy/Combined results carefully.

The notebook tests K=2..8 separately for Combat State, Economy, and Combined features. Numeric values are median-imputed and standardized; categorical/bool values are imputed and one-hot encoded.

### Agglomerative Hierarchical Clustering

Agglomerative clustering starts with one cluster per observation and repeatedly merges the closest clusters. The notebook uses **Ward linkage** with Euclidean distance. Ward chooses merges that cause the smallest increase in within-cluster variance.

Why include it:
- Does not require choosing K before building the hierarchy.
- Dendrogram exposes the sequence and merge distance of cluster combinations.
- Provides an independent comparison to centroid-based K-Means.

Limitations:
- Linkage construction is expensive (roughly quadratic memory/time in sample count).
- Ward favors compact groups and is sensitive to outliers.
- A dendrogram cut is a decision aid, not a uniquely correct K.

The dendrogram is computed on a deterministic sample of at most 350 observations from the already cleaned clustering sample. The same cleaned sample is used as the basis for K-Means and hierarchical clustering.

## 5. How K is selected

No single metric proves the correct number of clusters. Use all of the following:

1. **Elbow / inertia**: inertia always decreases as K increases. Find the point where additional clusters give diminishing improvement. The notebook estimates the elbow by the maximum perpendicular distance from the normalized inertia curve to the line joining its endpoints.
2. **Silhouette**: ranges from -1 to 1. Higher values suggest observations are closer to their own cluster than to neighboring clusters. Values near zero indicate overlap; negative values may indicate questionable assignments.
3. **Davies–Bouldin Index**: lower is better; it compares within-cluster scatter with between-cluster separation.
4. **Calinski–Harabasz Index**: higher is generally better; it compares between-cluster dispersion with within-cluster dispersion.
5. **Cluster sizes**: inspect the smallest cluster percentage. Tiny clusters may be valid rare states, but may also be outliers or unstable partitions.
6. **Domain interpretation**: inspect original-unit means/medians and standardized profile heatmaps. A statistically favorable K is not useful if clusters cannot be explained.

The notebook creates a transparent rank-based recommendation from Silhouette, Davies–Bouldin, and Calinski–Harabasz ranks, with a penalty when the smallest cluster is below 2%. Treat this as a candidate recommendation, not a proof of optimality. Review the elbow plot, cluster sizes, dendrogram, and feature profiles before making the final choice.

### Dendrogram reading

- Leaves represent observations or condensed subclusters.
- Each horizontal merge joins two branches.
- The vertical height represents the Ward merge distance.
- A large vertical jump suggests that relatively dissimilar groups are being merged; a horizontal cut below that jump gives a candidate cluster count.
- Compare the cut candidate with silhouette, DBI, CH, and cluster sizes. Do not infer K from visual height alone.

## 6. Interpretation workflow

For each feature group:
1. Report the selected K and all four K-selection diagnostics.
2. Report cluster count and percentage.
3. Compare original-unit feature means/medians per cluster.
4. Use standardized heatmaps to identify relative highs/lows.
5. Give a descriptive name only after inspecting the profile (for example, a high-health/high-utility state). Cluster IDs themselves have no intrinsic order.
6. If relating clusters to `round_winner`, do so only as a post-hoc descriptive analysis; do not include the target in the clustering input.

PCA is a two-dimensional projection for visualization. It discards information, so visible overlap/separation in PCA is not conclusive evidence of cluster quality.

## 7. Reproducibility and reporting checklist

- Record the dataset version, random seed, package versions, sample sizes, and train/test split.
- Keep preprocessing fitted only on training data for classification.
- Compare Random Forest, KNN, and Logistic Regression on the same validation rows.
- Report the association threshold and selected feature list.
- Report Isolation Forest contamination and the number of training rows removed; validation/test rows remain untouched.
- State that clustering used a deterministic sample and that silhouette used a smaller evaluation sample.
- State the hierarchical sample size and outlier filtering.
- Do not claim causal effects from correlations or feature importance.
- Do not report invented scores; regenerate all metrics by running the notebook from top to bottom.
- Obtain match/round identifiers before claiming generalization to unseen matches or rounds.

## 8. Key flow diagrams

```mermaid
flowchart TD
  A[Load snapshots] --> B[Audit and EDA]
  B --> C[Feature engineering]
  C --> D[Chronological train/test split]
  D --> E[Fit preprocessing on train only]
  E --> F[Feature selection + RF / KNN / Logistic Regression]
  F --> G[Macro-F1 / balanced accuracy / ROC-AUC]
  G --> H[Confusion matrix and feature interpretation]
```

```mermaid
flowchart TD
  A[Snapshot features; exclude round_winner] --> B[Build Combat / Economy / Combined groups]
  B --> C[Impute, scale numeric, encode categories]
  C --> D[Fit K-Means for K=2..8]
  D --> E[Elbow + Silhouette + DBI + CH + sizes]
  E --> F[Rank candidate K]
  F --> G[Profile original features and PCA]
  C --> H[Hierarchical sample]
  H --> I[Isolation Forest core sample]
  I --> J[Ward linkage and dendrogram]
  J --> K[Agglomerative K comparison]
  G --> L[Interpret clusters]
  K --> L
```


## 9. Expanded notebook workflow and expected outputs

The notebook is organized as an end-to-end experiment:

1. Dataset understanding and quality audit: dimensions, dtypes, missingness, duplicates, constant columns, cardinality, target distribution, and basic domain-bound checks.
2. EDA: feature distributions, team-side comparisons, and correlations. These are descriptive and do not establish causality.
3. Feature engineering and preprocessing: relative CT−T differences and totals, categorical encoding, numeric imputation/scaling, and chronological split. Classification preprocessing is fitted inside pipelines.
4. Outlier removal: Isolation Forest is fitted on the early training-fit pool only; flagged fit rows are removed, while internal validation and final test are preserved. The clustering sample is cleaned separately before K-Means and hierarchical clustering.
5. Classification: exactly three candidates — Random Forest, KNN, and Logistic Regression. Select features using absolute numeric correlation / point-biserial association and Cramer's V for categorical features, with an initial threshold of 0.15 and a top-10 fallback. Compare the three models on the same validation rows using Macro-F1 as the primary selection metric; also report accuracy, balanced accuracy, macro precision/recall, ROC-AUC, and confusion matrices. Tune all three using chronological folds on training only.
6. Clustering: K-Means on Combat State, Economy, and Combined feature groups; evaluate K=2..8 using inertia, Silhouette, Davies–Bouldin, Calinski–Harabasz, and cluster sizes.
7. Hierarchical comparison: deterministic sample (up to 350 rows) from the already cleaned clustering sample, Ward linkage, truncated dendrogram, cophenetic correlation, and Agglomerative clustering comparison.
8. Cluster interpretation: recommended K is a candidate based on a composite rank of three validity metrics with a small-cluster penalty. Review the dendrogram, sizes, original-unit mean/median profiles, and heatmaps before naming clusters.
9. Final reporting: report only metrics produced by running the notebook from top to bottom. Never invent expected scores.

Expected outputs include audit tables, EDA charts, outlier removal report and anomaly-score plots, selected-feature association table, three-model comparison and tuning tables, Random Forest feature importance and representative tree diagram, ROC and precision-recall curves, count and normalized confusion matrices, K-selection plots, two dendrogram views, cophenetic correlation, hierarchical metric comparisons, cluster sizes, numeric/categorical cluster profiles, boxplots, heatmaps, PCA projections for each feature group, and an explicit limitations checklist.
