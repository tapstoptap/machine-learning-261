# T1 — Bank Marketing: pre-call deposit subscription prediction

This section is intended for the team's combined PDF report.
Results below come from the completed full-data Colab experiment archive supplied
by the user. Peer review and the combined PDF remain pending.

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
as test (approximately 20%). In the recorded Colab run it gives 32,953 training and 8,223 test rows. No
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

The Colab experiment archive is now the primary source for results and feature
files. Earlier local output is retained separately in the workspace under
`tmp/t1-local-before-colab/` and is not included in the commit. The user's report
of completed Run all is supported by the exported results; an executed notebook
file with outputs has not been supplied. Peer approval, meeting evidence and
final submission are not inferred from successful experiment execution.

<!-- MEASURED_RESULTS -->

## Measured Google Colab results

These are the primary results for report assembly. The user completed the Colab
run and supplied `outputs_tabular.zip`; archive integrity, output completeness,
array shapes, labels against the source CSV, and disjoint holdout predictor
groups were checked locally. Provenance is recorded in
`reports/results/tabular_colab_validation.json`. The executed notebook with
rendered outputs was not supplied; the GitHub link alone does not preserve a
runtime's execution outputs or identify the exact commit used by that runtime.

The experiment orchestration took **19.14 minutes** (1148.5 seconds), covering EDA,
18 traditional configurations, MLP, four ablations and feature export. This is
below the team's 30-minute target for this measured stage, not a measurement
of setup/download plus the entire notebook. No training subsample was used.

Environment: Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, serial jobs.
The split contains **32,953 training rows and 8,223 test rows**. These differ
from earlier local runs (scikit-learn 1.9.x). A seed does not guarantee the same
group split across library versions. Compare configurations within this run;
do not compare scores from the two different holdouts as a controlled model
comparison. Reproduce with the recorded versions and use the saved source row
IDs to audit the exact partitions.

| ID | Model | Scaler | PCA | CV macro F1 | CV std | Test accuracy | Test macro F1 | Search s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | LR | standard | off | 0.6766 | 0.0066 | 0.8299 | 0.6675 | 17.3 |
| 2 | SVM | standard | off | 0.6761 | 0.0067 | 0.8291 | 0.6668 | 17.0 |
| 3 | RF | standard | off | 0.7140 | 0.0082 | 0.8707 | 0.7086 | 34.5 |
| 4 | LR | standard | 90% | 0.6632 | 0.0080 | 0.8136 | 0.6536 | 15.9 |
| 5 | SVM | standard | 90% | 0.6580 | 0.0088 | 0.8063 | 0.6478 | 15.6 |
| 6 | RF | standard | 90% | 0.7063 | 0.0065 | 0.8781 | 0.6946 | 164.2 |
| 7 | LR | standard | 95% | 0.6634 | 0.0085 | 0.8131 | 0.6536 | 16.5 |
| 8 | SVM | standard | 95% | 0.6571 | 0.0094 | 0.8041 | 0.6457 | 16.4 |
| 9 | RF | standard | 95% | 0.7060 | 0.0067 | 0.8796 | 0.6974 | 165.5 |
| 10 | LR | minmax | off | 0.6759 | 0.0066 | 0.8282 | 0.6658 | 18.3 |
| 11 | SVM | minmax | off | 0.6760 | 0.0067 | 0.8290 | 0.6666 | 17.5 |
| 12 | RF | minmax | off | 0.7139 | 0.0082 | 0.8706 | 0.7082 | 33.2 |
| 13 | LR | minmax | 90% | 0.6550 | 0.0093 | 0.8024 | 0.6439 | 16.3 |
| 14 | SVM | minmax | 90% | 0.6431 | 0.0089 | 0.7866 | 0.6335 | 15.8 |
| 15 | RF | minmax | 90% | 0.6870 | 0.0047 | 0.8732 | 0.6846 | 158.9 |
| 16 | LR | minmax | 95% | 0.6534 | 0.0092 | 0.8029 | 0.6462 | 15.7 |
| 17 | SVM | minmax | 95% | 0.6437 | 0.0102 | 0.7877 | 0.6349 | 16.0 |
| 18 | RF | minmax | 95% | 0.6893 | 0.0060 | 0.8732 | 0.6861 | 198.0 |

| Family | CV macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- |
| traditional | 0.7140 | 0.8707 | 0.6870 | 0.7417 | 0.7086 | 0.8790 |
| mlp | 0.6564 | 0.9047 | 0.7774 | 0.6278 | 0.6660 | 0.8873 |
| majority baseline | n/a | 0.8919 | 0.4459 | 0.5000 | 0.4714 | 0.8409 |

The training-CV winner is **config 3: Random Forest, StandardScaler, PCA off,
80 trees, depth 16, minimum leaf size 3 and balanced class weights**. Its test
macro F1 is **0.7086**, compared with **0.6660** for MLP. MLP selects alpha=0.01.
Although MLP has higher accuracy (90.47% versus 87.07%), RF has higher macro
recall (0.7417 versus 0.6278) and macro F1. Under the imbalanced target, this
supports the choice of macro F1 as the selection criterion. The difference is
specific to this neural baseline and its unweighted/accuracy-based early stopping.

RF without PCA performs almost identically under Standard and MinMax scaling;
the small CV difference is below fold dispersion and does not establish scaler
superiority. PCA generally reduces CV macro F1 in this grid. Preserving variance
does not ensure preserving target information, and rotating encoded variables
can make axis-aligned tree splits less effective. LR and SVM also lose CV macro
F1 with PCA here. These are observed patterns rather than causal conclusions.

| Unknown handling | Class weights | CV macro F1 | Test accuracy | Test macro F1 |
| --- | --- | --- | --- | --- |
| impute | none | 0.6629 | 0.9048 | 0.6690 |
| impute | balanced | 0.7140 | 0.8707 | 0.7086 |
| category | none | 0.6582 | 0.9051 | 0.6686 |
| category | balanced | 0.7146 | 0.8671 | 0.7044 |

For imputed RF, class weighting changes test macro F1 from 0.6690
to 0.7086, while accuracy changes from 0.9048 to
0.8707. Keeping unknown as a category under balanced weighting gives
CV macro F1 0.7146 and test macro F1 0.7044, compared
with 0.7140 and 0.7086 for mode imputation. Treat these
as diagnostic results; they do not retroactively replace the main-grid winner.

Saved features have **57 columns**, shapes **(32953,57)** and **(8223,57)**,
and are float32. Labels, CSV row IDs and the matching preprocessing config
accompany them. Each file is below 50 MB. Peer review, the combined report PDF,
and final verification against the team's submission tag remain pending.
