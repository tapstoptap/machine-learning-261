# Machine Learning Course Assignment

## Course
| | |
|---|---|
| Course | Machine Learning |
| Course code | CO3117 |
| Semester | Semester I, Academic Year 2026–2027 |
| University | Ho Chi Minh City University of Technology, VNU-HCM, Faculty of Computer Science and Engineering |
| Instructor | Dr. Truong Vinh Lan |

## Members
| Full name | Student ID | Email | Task |
|---|---|---|---|
| Phuc (TBD) | TBD | TBD | Lead, shared modules, report |
| Nguyễn Cáp Quốc Khánh | 2452500 | TBD | T1 Tabular |
| Quang (TBD) | TBD | TBD | T2 Text |
| Minh (TBD) | TBD | TBD | T3 Image |

## Objectives
- Build configurable traditional machine learning pipelines for tabular, text and image data: EDA, preprocessing, feature extraction, training and evaluation.
- Compare configurations and explain the results.
- Compare a deep learning model (MLP) with the traditional pipeline on the tabular task.

## Running the notebooks
1. Open a notebook from `notebooks/` in Google Colab.
2. Choose **Runtime → Run all**.

Each notebook installs any extra libraries, downloads its data from a public link and writes its results. No cloud drive mounting is needed.

| Task | Dataset | Notebook | Colab link |
|---|---|---|---|
| T1 Tabular | UCI Bank Marketing (keep; Colab results verified) | [task1_tabular.ipynb](notebooks/task1_tabular.ipynb) | [Colab (development branch)](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/t1/bank-marketing/notebooks/task1_tabular.ipynb) |
| T2 Text | AG News | [notebooks/task2_text.ipynb](notebooks/task2_text.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/t2/ag/notebooks/task2_text.ipynb) |
| T3 Image | EuroSAT RGB (draft) | TBD | TBD |

## Project structure
```
configs/      experiment configs (YAML)
notebooks/    Colab notebooks, one per task
modules/      Python modules: common/, tabular/, text/, image/
features/     extracted features and links to large files
reports/      figures, results, meeting minutes, contribution log, PDF report
```
See [WORKFLOW.md](WORKFLOW.md) for the team plan.

## Report
PDF report: TBD

### T1 local execution and review

Python 3.10+ with `numpy pandas scikit-learn matplotlib PyYAML threadpoolctl`
(scikit-learn >=1.2). From the repository root:

```bash
python -m modules.tabular.experiments
```

The first command downloads UCI's nested archive automatically. For an existing
CSV, add `--data /path/to/bank-additional-full.csv`; for a quick train-only
subsample, add `--train-size 8000`. The default uses all training rows, 5-fold
grouped stratified CV, 18 traditional configs, an MLP comparison and 4 ablations.
The notebook follows `notebooks/_template.ipynb`: section 1 sets `TASK`,
`REPO_REF` and `SUBSAMPLE`; `load_data` reads `cfg["subsample"]`.
The grouped T1 adapter preserves common runner output fields without changing
`modules/common`. See [T1 report section](reports/tabular_report.md) and
[T1 handoff / push instructions](reports/tabular_handoff.md).

T1 primary artifacts are from the user-completed Colab run: experiment time
19.14 minutes, scikit-learn 1.6.1, no subsampling. See
[Colab evidence](reports/results/tabular_colab_validation.json). The executed
notebook output file is not included; peer review and submission-tag verification
remain pending.
