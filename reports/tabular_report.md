# T1 — Bank Marketing: pre-call deposit subscription prediction

Owner: Khanh (@KhanhQuoc2926). This section is intended for the team's combined
PDF report, assembled by Phuc. Results below come from the local full-data run;
a fresh Google Colab execution and peer review remain pending.

Template alignment: the unchanged `_template.ipynb` demo was executed locally
with a headless plotting backend; its SHA-256 is recorded in
`tabular_template_demo_validation.json`. T1 is derived from that template and
sets `TASK`, `REPO_REF`, `SEED`, and `SUBSAMPLE` in section 1. The canonical
sampling interface is `cfg["subsample"]`, applied to train only. Existing
`data.train_size` configs are supported when the canonical key is absent.

## Dataset and task

We keep UCI Bank Marketing, `bank-additional-full.csv` (semicolon separated).
The public download contains a nested `bank-additional.zip`. The dataset has
41,188 observations, 20 inputs (10 numeric, 10 categorical) and a binary target,
`y`: 36,548 no and 4,640 yes (11.27% positives). It satisfies the assignment's
categorical/missing-value requirements because missing categorical entries are
encoded as `unknown`, rather than literal NaN. Six categorical columns contain
this code; 10,700 rows (25.98%) have at least one. No numeric input has NaN in
the supplied file. Source: Moro, Cortez & Rita (2014), *A Data-Driven Approach
to Predict the Success of Bank Telemarketing*, Decision Support Systems,
doi:10.1016/j.dss.2014.03.001. Public archive URL is recorded in the notebook.

The prediction scenario is a campaign contact before its outcome is known.
`duration` is unavailable before the call and strongly reveals the outcome, so
it is excluded in every experiment. This task is predictive, not a causal
estimate of the effect of contacting a client.

## Data integrity and split protocol

Only the 12 exact raw duplicate records are removed, leaving 41,176 rows.
Removing `duration` exposes additional repeated input vectors; some have
conflicting outcomes and may represent distinct clients. We retain them rather
than resolve labels by majority or delete ambiguous clients. We group identical
usable predictors, excluding target/duration, in both the holdout split and CV.
The five-way stratified group split uses seed 42, with the first fold reserved
as test (approximately 20%). It gives 32,942 training and 8,234 test rows. No
usable input vector crosses the partitions. Training is not subsampled in the
reported run. Original CSV row IDs are retained with feature exports.

The T1-specific runner adapter uses `StratifiedGroupKFold` while preserving the
team's config expansion, metrics, plot utilities, classifier step name and
results schema. This is a deliberate extension to the shared row-stratified
split, needed to prevent overlap of repeated input vectors. It leaves T2/T3's
shared modules unchanged. Hyperparameters and the best traditional configuration
are selected exclusively by mean **training CV macro F1**. The held-out test
partition is evaluated once for each final configuration for reporting; its
scores do not choose the winner or tune thresholds. Classification thresholds
remain each estimator's defaults. All CV candidates and per-fold scores are
saved as CSV, including the candidates not selected.

## EDA and preprocessing decisions

Training-only EDA includes target distribution, literal and coded missing
values, numeric descriptive statistics, IQR outlier fractions, numeric
histograms, correlations and all ten categorical distributions. Raw structural
counts are stored in `tabular_data_audit.json`. EDA figures are saved as
`tabular_eda_*.png`. We do not discard plausible age/campaign outliers merely
because they exceed an IQR rule. Correlated economic indicators motivate a
controlled PCA comparison. No test-label exploration guides these decisions.

`pdays=999` means no previous contact (39,673 raw rows, 96.32%), not a 999-day
interval. We replace it with 0 and add `previously_contacted`; a zero placeholder
is therefore distinguishable from an actual elapsed interval. This stateless
domain rule is applied consistently at training and prediction time. Numeric
median imputation is included for robustness if future numeric NaNs occur.

In the main grid, categorical `unknown` becomes missing and is filled with the
training-fold mode, followed by one-hot encoding. An ablation keeps `unknown`
as a separate category, since missingness may carry information. Unseen
categories at prediction time are ignored by the encoder rather than causing
failure. We do not infer any category vocabulary from test data.

Numeric inputs use either StandardScaler or MinMaxScaler with configurable
`feature_range` (main grid: [0,1]). One-hot columns remain 0/1. PCA acts on the
combined encoded matrix, using the full SVD solver and either no reduction,
90%, or 95% preserved variance. Because categorical columns are not individually
standardised, PCA is influenced by their frequencies; retained variance does
not mean retained predictive information. Imputation, encoding, scaling and PCA
are fitted inside each training fold through an sklearn Pipeline.

## Experiments

The main comparison crosses two scalers, three PCA choices and three models
(18 configurations), with five grouped stratified CV folds and two candidates
per configuration (180 CV fits plus full-train refits):

| Model | Searched parameters | Fixed parameters |
|---|---|---|
| Logistic regression | C = 0.1, 1.0 | max_iter=1500, class_weight=balanced |
| Linear SVM | C = 0.1, 1.0 | LinearSVC, dual=False, max_iter=10000, balanced |
| Random forest | max_depth = 8, 16 | 80 trees, min_samples_leaf=3, balanced |

Linear SVM avoids the large computational cost of an RBF kernel on about 33k
training examples. Seed 42 is used throughout. Serial jobs and one numerical
thread limit memory/CPU oversubscription; hardware-dependent timing is measured
rather than assumed to transfer to Colab.

For the neural comparison, a two-hidden-layer MLP (64,32), ReLU activations,
Adam optimiser, maximum 150 epochs, is trained on the same training rows and
the representation selected by traditional-model CV. Alpha = 0.0001 or 0.01
is selected by the same five grouped CV folds. Early stopping uses a 15%
training-internal validation partition with patience 12. It never uses the
held-out test. The internal early-stopping split is ordinary stratified rather
than grouped; grouped outer CV and the untouched holdout remain the evaluation
boundary. MLP uses its default accuracy criterion for early stopping and has
no class weighting in this implementation. Thus the comparison is a modest
neural baseline, not an exhaustive search of neural architectures or a fully
matched weighting experiment.

Four additional ablations hold the selected traditional model, its selected
hyperparameters, scaling and PCA fixed, crossing unknown handling (impute or
category) and class weighting (none or balanced). They are diagnostic and are
not used to retrospectively replace the main CV-selected winner. A majority
baseline predicts the most frequent training label for all test rows.

## Artifacts, reproducibility and limits

`tabular.csv`, `tabular_mlp.csv`, `tabular_ablation.csv`,
`tabular_comparison.csv` contain accuracy, macro/weighted precision, recall and
F1, CV mean/std and search/refit time. Confusion matrices label 0=no, 1=yes.
`tabular_run.json` records the library versions, selected config and wall time;
`tabular_selected_config.json` records the chosen preprocessing and parameters.

The selected traditional preprocessing is refitted only on full training data
and used to save `X_train.npy`, `X_test.npy` (float32), matching labels and CSV
row IDs. `manifest.json` records their shapes, sizes, target mapping and config.
These files are inputs for downstream reuse; CV itself always fits its own
preprocessing, never the globally exported train features.

The data is chronological (2008–2010), but the team's evaluation uses a random
stratified protocol. Grouping identical inputs avoids vector overlap; there
are no client IDs to guarantee independence of all contacts. Results should
not be interpreted as guaranteed future-period performance. A chronological
holdout, calibration/threshold work and independent data would be appropriate
extensions. We cannot establish that another team's preprocessing is different
without seeing its work; this implementation documents its own rationale.

The public archive download, local full-data experiments, regression tests,
and local notebook execution are recorded separately from pending fresh-Colab
verification. The group must confirm runtime <=30 minutes on free Colab, use a
declared train subsample if necessary, then switch the notebook ref to the
published `v1.0-submission` tag. No meeting evidence, peer approval, contribution
hours or final PDF submission is fabricated by this implementation.

<!-- MEASURED_RESULTS -->

## Measured local results

The full run took **10.48 minutes** (628.7 seconds), including EDA,
18 traditional configurations, MLP, four ablations and feature export. Environment:
Python 3.13.12, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1,
serial jobs. This timing is local evidence, not a free-Colab measurement.

| ID | Model | Scaler | PCA | CV macro F1 | CV std | Test accuracy | Test macro F1 | Search s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | LR | standard | off | 0.6763 | 0.0070 | 0.8306 | 0.6765 | 14.4 |
| 2 | SVM | standard | off | 0.6748 | 0.0068 | 0.8301 | 0.6759 | 15.5 |
| 3 | RF | standard | off | 0.7046 | 0.0077 | 0.8597 | 0.7044 | 24.7 |
| 4 | LR | standard | 90% | 0.6625 | 0.0091 | 0.8171 | 0.6646 | 13.2 |
| 5 | SVM | standard | 90% | 0.6567 | 0.0091 | 0.8079 | 0.6565 | 12.5 |
| 6 | RF | standard | 90% | 0.7009 | 0.0050 | 0.8612 | 0.6958 | 63.5 |
| 7 | LR | standard | 95% | 0.6621 | 0.0081 | 0.8158 | 0.6633 | 13.6 |
| 8 | SVM | standard | 95% | 0.6563 | 0.0078 | 0.8063 | 0.6554 | 15.1 |
| 9 | RF | standard | 95% | 0.7009 | 0.0071 | 0.8625 | 0.6993 | 64.4 |
| 10 | LR | minmax | off | 0.6755 | 0.0066 | 0.8306 | 0.6765 | 16.1 |
| 11 | SVM | minmax | off | 0.6746 | 0.0068 | 0.8300 | 0.6758 | 15.7 |
| 12 | RF | minmax | off | 0.7046 | 0.0077 | 0.8600 | 0.7049 | 26.8 |
| 13 | LR | minmax | 90% | 0.6549 | 0.0074 | 0.8075 | 0.6565 | 13.6 |
| 14 | SVM | minmax | 90% | 0.6432 | 0.0071 | 0.7923 | 0.6462 | 13.3 |
| 15 | RF | minmax | 90% | 0.6681 | 0.0070 | 0.8260 | 0.6689 | 60.4 |
| 16 | LR | minmax | 95% | 0.6531 | 0.0063 | 0.8048 | 0.6543 | 13.2 |
| 17 | SVM | minmax | 95% | 0.6432 | 0.0066 | 0.7931 | 0.6472 | 13.9 |
| 18 | RF | minmax | 95% | 0.6802 | 0.0066 | 0.8391 | 0.6827 | 70.8 |

| Family | CV macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- |
| traditional | 0.7046 | 0.8600 | 0.6810 | 0.7461 | 0.7049 | 0.8706 |
| mlp | 0.6489 | 0.8963 | 0.7537 | 0.6128 | 0.6464 | 0.8766 |
| majority baseline | n/a | 0.8873 | 0.4436 | 0.5000 | 0.4701 | 0.8343 |

The training-CV winner is **config 12: Random Forest, MinMax [0,1], PCA off,
80 trees, depth 16, minimum leaf size 3, balanced class weights**. Its test macro
F1 is 0.7049, compared with 0.6464 for MLP and 0.4701 for the majority baseline.
RF predicts 556 of 928 positives correctly (positive recall 59.91%), with 781
false positives (positive precision 41.59%). MLP predicts 229 of 928 positives
(24.68% recall), with 155 false positives (59.64% precision). MLP's higher
accuracy (89.63% versus RF's 86.00%) therefore does not imply better balanced
class performance; it misses more positive clients. These conclusions describe
the tested architecture and imbalance treatment, not all neural models.

Without PCA, numeric scaler choice has almost no effect on RF, as expected from
tree splits' near-invariance to monotone rescaling. The CV difference between
Standard and MinMax RF is only about 0.00002, far below fold dispersion; it is
not evidence that MinMax is intrinsically better for RF. PCA generally lowers
CV macro F1 here. Variance preservation can remove low-variance signals and
rotating one-hot inputs can make axis-aligned tree splits less effective. LR
and SVM also lose macro F1 with PCA in this grid. These are empirical patterns,
not a causal proof that dimensionality reduction is always harmful.

| Unknown handling | Class weights | CV macro F1 | Test accuracy | Test macro F1 |
| --- | --- | --- | --- | --- |
| impute | none | 0.6592 | 0.8993 | 0.6626 |
| impute | balanced | 0.7046 | 0.8600 | 0.7049 |
| category | none | 0.6592 | 0.8998 | 0.6624 |
| category | balanced | 0.7060 | 0.8609 | 0.7056 |

Class weighting materially improves macro F1 (imputed RF: 0.6626 to 0.7049
on test), trading majority-class accuracy for minority recall. Keeping unknown
as a category gives only a small improvement with weighting (CV 0.7060 versus
0.7046; test 0.7056 versus 0.7049). This change is small relative to CV fold
variation and should not be presented as a robust superiority claim. We keep
the prespecified main-grid winner; the ablation is diagnostic.

Saved feature arrays have **57 columns**, with shapes (32942,57) and (8234,57).
Each file is under 50 MB, and the manifest accompanies labels and source row IDs.
Four regression tests pass; all five real-data CV folds have disjoint predictor
groups, and the public-archive CSV equals the supplied local CSV exactly.
The notebook schema and code cells are checked locally in cached-results mode;
the notebook retains RUN_EXPERIMENTS=True for a real fresh run. Fresh Colab
verification and the group's submission tag remain pending.
