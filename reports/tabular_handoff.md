# T1 handoff: Bank Marketing

This document describes the T1 implementation, its integration with the shared
skeleton, and the checks required before submission. Review assignments and
report assembly responsibilities follow `WORKFLOW.md`.

## Run locally

Use Python >=3.10 and scikit-learn >=1.2. From the repository root:

```powershell
python -m pip install numpy pandas scikit-learn matplotlib PyYAML threadpoolctl
python -m modules.tabular.experiments
```

The experiment command downloads the public UCI archive automatically. To use
an existing CSV, supply its path:

```powershell
python -m modules.tabular.experiments --data /path/to/bank-additional-full.csv
```

Use `--train-size 8000` for a stratified training-only subsample; the test set
stays fixed. The default uses all training rows. Serial jobs (`--n-jobs 1`)
limit CPU oversubscription. The primary Colab experiment time is recorded in
`reports/results/tabular_run.json`: 19.14 minutes. Setup/download time is separate.

## Notebook and shared interfaces

The notebook is derived from `notebooks/_template.ipynb`. Section 1 sets:

```python
TASK = "tabular"
REPO_REF = "t1/bank-marketing"
SEED = 42
SUBSAMPLE = None
```

Push the branch before opening the notebook in Colab: Colab clones the code
from GitHub. `SUBSAMPLE` is passed as `cfg["subsample"]`. The CLI's
`--train-size` option sets the same key. Legacy `data.train_size` configs remain
supported only when `subsample` is absent.

- `pipeline.py` exports `load_data(cfg)`, `build_pipeline(cfg)`, and
  `extract_features(cfg, X)`. The classifier step is named `model`.
- The T1 runner reuses shared config, metrics and plotting utilities. It uses
  `StratifiedGroupKFold` to keep identical usable input vectors in one partition
  during holdout splitting and CV, including observations with conflicting labels.
- The results retain the common runner's columns and add CV standard deviation.
- T2/T3 and `modules/common` are unchanged. Final feature export fits preprocessing
  on training data only and applies it to both partitions.

## Outputs for review and report assembly

| Output | Purpose |
|---|---|
| `reports/results/tabular.csv` | 18 traditional configurations |
| `reports/results/tabular_mlp.csv` | MLP CV and test metrics |
| `reports/results/tabular_comparison.csv`, `tabular_dl.csv` | CV-selected traditional model versus MLP |
| `reports/results/tabular_ablation.csv` | Four unknown-handling/class-weight diagnostics |
| `reports/results/tabular*_cv_*.csv` | All hyperparameter candidates and fold scores |
| `reports/results/tabular_baseline.csv` | Training-majority baseline |
| `reports/results/tabular_selected_config.json` | Selected preprocessing and hyperparameters |
| `reports/results/tabular_run.json` | Environment, configuration and elapsed time |
| `reports/figures/tabular*.png` | EDA, CV comparison and confusion matrices |
| `reports/tabular_report.md` | T1 section for the combined PDF report |
| `features/tabular/*.npy`, `manifest.json` | Train/test vectors, labels, source row IDs and provenance |

Each feature file is below 50 MB. Do not commit downloaded datasets, virtual
environments or `outputs_tabular.zip`. Feature links are in `features/LINKS.md`.

## Validation status

- Full-data local experiments completed: 18 traditional configurations, MLP and
  four ablations.
- The unchanged demo template was executed locally with headless plotting.
  Evidence: `reports/results/tabular_template_demo_validation.json`.
- All T1 notebook code cells executed locally in cached-results mode using the
  completed full-data artifacts. The source retains `RUN_EXPERIMENTS = True`.
  Evidence: `reports/results/tabular_notebook_validation.json`.
- The user reports a completed Colab Run all and supplied the resulting archive.
  All expected experiment rows, feature arrays, labels and split separation were
  verified. Evidence: `reports/results/tabular_colab_validation.json`. The
  executed notebook with outputs was not supplied; the GitHub source link does
  not preserve session outputs. Peer review remains pending.
- Primary results and features are from Colab with scikit-learn 1.6.1. Earlier
  local artifacts remain in workspace-only `tmp/t1-local-before-colab/`.
  Different library versions can change grouped split membership despite seed 42.

## Branch and publication

The development branch is `t1/bank-marketing`. Start from `common/skeleton`
until it is merged, then from `main`, following the team's workflow. Run Git
commands in the actual cloned repository, not in a downloaded skeleton without
`.git`. Inspect staged changes before committing:

```powershell
git branch --show-current
git diff --cached --stat
git commit -m "Add T1 Bank Marketing pipeline and MLP comparison"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed; stop here.' }
git push -u origin t1/bank-marketing
```

If the initial commit already exists, stage subsequent changes and create
another descriptive commit before pushing. Open a PR against the team's active
integration branch and request the assigned T1 review. Merge only the T1 updates
to shared documentation if other members have changed those files.

## Remaining submission checks

1. Preserve the completed Colab notebook with outputs using Download .ipynb.
   For final tag verification, open a fresh Colab runtime and select Run all.
   Record the commit, elapsed time, logs and output bundle. If sampling is needed
   to meet the 30-minute target, disclose the training sample size.
2. Confirm the dataset choice on the PR after that check. Do not claim Colab
   verification based solely on a local execution.
3. Obtain the assigned T1 review and hand the report section to the report lead.
   The T1 owner also reviews T3 when that implementation is available.
4. Complete member details and actual contribution records in the shared report.
5. Once `v1.0-submission` is published, update the notebook reference and Colab
   link to that tag, then perform the final fresh-runtime check. The report lead
   assembles the combined PDF and submission package.
