# CS:GO Round Snapshots — Methodology Guide

This document explains the algorithms, model-selection criteria, and interpretation workflow used by the notebook.

## 1. Problem definition

The dataset contains 122,410 snapshots and 97 columns. The supervised target is `round_winner` (CT or T). The unsupervised task groups snapshots by match state without using `round_winner`.

Important data limitations:
- There is no `match_id` or `round_id`. Adjacent snapshots may belong to the same round and are not guaranteed independent.
- The notebook's chronological 80/20 split is only defensible if source row order is meaningful. It is not a substitute for GroupShuffleSplit/GroupKFold using match or round IDs.
- The observed target distribution is close to balanced (CT 60,004; T 62,406), but always recompute this from the current dataset.
- Outliers are inspected, not automatically deleted. Unusual economy or equipment states may be legitimate gameplay states.

## 2. Classification algorithms

Classification learns a mapping from feature vector X to a known label y. The notebook compares a Dummy baseline and six classifiers.

| Algorithm | Core idea | Reason to include | Main limitation |
|---|---|---|---|
| DummyClassifier | Predicts using a simple prior/majority rule | Establishes the minimum baseline that feature-based models must beat | Does not learn feature relationships |
| Logistic Regression | Linear score transformed to class probability by the sigmoid | Fast, interpretable baseline; tests whether a linear boundary is adequate | Cannot directly capture complex non-linear interactions |
| K-Nearest Neighbors | Predicts from labels of nearby observations | Tests whether similar match states have similar winners | Sensitive to scale, high dimensions, and inference cost |
| Decision Tree | Recursively splits features using threshold rules | Captures non-linear rules and interactions; relatively explainable | Can overfit and be unstable |
| Random Forest | Averages many trees trained with bootstrap samples and random feature subsets | Reduces variance and captures non-linear interactions | Less transparent; impurity importance may be biased |
| Extra Trees | Tree ensemble with additional randomness in split thresholds | Tests whether stronger randomization improves generalization | Can underfit; still less interpretable than linear models |
| SVM with RBF kernel | Finds a maximum-margin boundary in a kernel-induced non-linear space | Strong non-linear margin-based comparison | Expensive on large data; trained on a deterministic subset (up to 3,000 rows) |

### 2D decision-boundary visualization

The notebook transforms a deterministic sample of training rows with the selected model's already-fitted preprocessing pipeline, then projects the encoded features to two PCA components. Four separate visual-only classifiers (Logistic Regression, KNN, Decision Tree, and Random Forest) are fitted in this 2D space. Their regions are plotted with the later portion of the ordered training sample as a visual validation overlay.

**Important:** these plots are not the decision boundaries of the original full-feature classifiers. PCA compresses information, and the visual classifiers are trained only on two coordinates. Use the plots to understand whether CT/T observations appear separable in this projection, not to replace the full-feature validation/test metrics or to claim model equivalence.

### Additional classification diagnostics

The notebook also includes:
- Test-set feature scatter plots with actual CT/T labels and **X** markers for incorrect predictions.
- A confusion/error count table and correct-vs-misclassified boxplots for selected raw features.
- A correlation heatmap for the most variable numeric training features.
- Positive-class probability distributions, a calibration curve, Brier score, and prediction-confidence histogram when the selected model exposes predict_proba.

These are diagnostic views. Correlation is not causation, calibration is estimated on the held-out test subset and should not be used to tune the model, and visible separation in a two-feature scatter does not imply causal influence.

### Preprocessing

- Numeric columns: median imputation followed by StandardScaler.
- Categorical columns: most-frequent imputation followed by OneHotEncoder.
- Boolean columns are treated as categorical strings before imputation/encoding to avoid boolean dtype errors in SimpleImputer.
- Preprocessing is inside each model Pipeline, so it is fitted only on training data.

### Metrics and model choice

- Accuracy: fraction of all predictions that are correct.
- Balanced accuracy: average recall across classes; useful when class frequencies differ.
- Precision: among predictions for a class, how many are correct.
- Recall: among actual members of a class, how many were found.
- Macro-F1: F1 computed independently for each class and averaged equally.
- ROC-AUC: discrimination across probability thresholds (binary positive class T in the notebook).
- Confusion matrix: reveals CT-to-T and T-to-CT errors.

Choose the main classifier using macro-F1 on an internal chronological validation split carved from the training partition. The held-out test set is not used to rank models or choose hyperparameters. After selecting the model, evaluate it once on the untouched test partition. KNN/SVM test inference is capped at 3,000 deterministic rows to control memory. The notebook also reports ROC and precision-recall curves, count and normalized confusion matrices, and feature importance or coefficient magnitude where available. Hyperparameter tuning uses TimeSeriesSplit on a deterministic training subset, at most 3,000 rows, two CV splits, a small grid, and `n_jobs=1`.

### KNN neighbor-count selection

The notebook selects the KNN neighbor count instead of assuming a fixed value. It evaluates K = 3, 5, 7, 9, 11, 15, 21, 25, 31, 41, and 51 with three-fold `TimeSeriesSplit` on a deterministic, chronologically ordered subset of the training partition (up to 8,000 rows). The preprocessing pipeline is refitted inside each fold to avoid fitting transformations on validation or test observations.

For every K, the notebook reports mean and standard deviation for Accuracy, Macro-F1, and ROC-AUC, and plots all three metrics with their own fold standard deviations as error bars. **Macro-F1 is the primary selection metric**, matching the notebook's classifier-ranking policy; ROC-AUC is reported as a secondary diagnostic. The selected K is then used in the initial KNN-vs-classifier comparison. The untouched validation and test partitions are not used to select K.

If KNN is later included among the top model candidates for the separate GridSearchCV stage, that stage keeps the selected K fixed and compares the `weights` setting (`distance` vs `uniform`).

### Resource-aware execution (8 GB RAM)

The notebook uses conservative sample limits for a Windows 11 + WSL2 environment with 8 GB host RAM:
- Logistic Regression and Decision Tree use the training partition; Random Forest and Extra Trees use up to 50,000 rows.
- KNN uses up to 8,000 training rows and a deterministic test subset of up to 3,000 rows because neighbor-distance calculations can consume substantial memory.
- RBF SVM uses up to 3,000 training rows and a deterministic test subset of up to 3,000 rows.
- Only the current best initial classifier is retained in memory; other fitted pipelines are released after scoring. ROC curves use stored probability vectors rather than retaining every model.
- Hyperparameter tuning uses up to 3,000 training rows, two `TimeSeriesSplit` folds, small grids, and `n_jobs=1`.
- K-Means uses up to 6,000 snapshots; Silhouette is calculated on a deterministic subset of up to 800 rows. Hierarchical clustering uses up to 350 observations. PCA is calculated on up to 3,000 rows.

These sample limits reduce memory pressure and runtime, but scores for KNN/SVM and sampled clustering diagnostics are estimates on the stated subsets. Report each sample size alongside the metric. If the kernel still restarts, lower the constants in the notebook's setup cell before running all cells.

## 3. Outlier analysis

Three complementary techniques are used:

1. **IQR rule**: for each numeric feature, flag values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR. This is a univariate rule; it does not consider feature combinations.
2. **Isolation Forest**: isolates unusual observations using randomized partition trees. Shorter isolation paths indicate more unusual observations. It can identify multivariate anomalies, but its anomaly fraction depends on contamination and should not be interpreted as a definitive error rate.
3. **Local Outlier Factor (LOF)**: compares each observation's local density with the density of its nearest neighbors. It can reveal locally unusual observations that global methods may miss. It is run on a deterministic sample because neighbor search can be expensive.

Outliers should be reviewed against game mechanics and source quality before removal. The notebook intentionally preserves them for clustering/classification unless a documented data-quality reason exists.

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

The dendrogram is computed on a deterministic sample of at most 350 Combined observations. Isolation Forest removes 3% of isolated observations from this dendrogram-only sample so a single extreme point does not dominate the vertical scale. This does not modify the K-Means dataset.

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
- Compare every classifier with Dummy.
- State that SVM used a subset.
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
  E --> F[Dummy + six classifiers]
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
4. Outlier analysis: IQR (univariate), Isolation Forest and LOF (multivariate sample-based). No anomaly is automatically removed from the main dataset. Any removal or clipping must have a documented data-quality/domain reason and should be compared as a separate experiment.
5. Classification: Dummy baseline plus Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, and RBF SVM. Compare accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC where available, confusion matrix, and training limitations. Tune only selected candidates on training data.
6. Clustering: K-Means on Combat State, Economy, and Combined feature groups; evaluate K=2..8 using inertia, Silhouette, Davies–Bouldin, Calinski–Harabasz, and cluster sizes.
7. Hierarchical comparison: deterministic Combined sample (up to 350 rows), Isolation Forest filtering for the dendrogram sample only, Ward linkage, truncated dendrogram, and Agglomerative clustering comparison. This filtering does not alter the K-Means dataset.
8. Cluster interpretation: recommended K is a candidate based on a composite rank of three validity metrics with a small-cluster penalty. Review the dendrogram, sizes, original-unit mean/median profiles, and heatmaps before naming clusters.
9. Final reporting: report only metrics produced by running the notebook from top to bottom. Never invent expected scores.

Expected outputs include audit tables, EDA charts, outlier score distributions, classifier comparison and tuning tables, ROC and precision-recall curves, count and normalized confusion matrices, feature importance, K-selection plots, two dendrogram views, cophenetic correlation, hierarchical metric comparisons, cluster sizes, numeric/categorical cluster profiles, boxplots, heatmaps, PCA projections for each feature group, and an explicit limitations checklist.
