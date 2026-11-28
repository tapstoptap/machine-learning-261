# WORKFLOW — ML Assignment (Semester I, 2026–2027)

> **Version 1.0 (28 Nov 2026).** Submission deadline: **Mon 30 Nov 2026, 23:59:00** (GMT+7). Internal target: **12:00** the same day. All times below are GMT+7.

Members: **Phuc** (lead), **Khanh**, **Quang**, **Minh**. The instructor approved a group of 4 (the handout says 2–3). Course code: **CO3117**.

---

## 1. What the handout requires

| Requirement | Detail |
|---|---|
| Mandatory | A full **traditional ML pipeline** on at least one data type: EDA → preprocessing → feature extraction → training → evaluation |
| Configurable pipeline | Techniques and parameters at each step are switchable by config |
| EDA | Mandatory for every task we do |
| Front-end | **Google Colab notebook**. `Runtime → Run all` must pass with no errors |
| Data | Downloaded from a **public link inside the notebook**. **No Google Drive or Dropbox mounting**. Extra installs run automatically in the notebook |
| Features | Extracted features/embeddings saved as **`.npy` or `.h5`**, attached or linked |
| Zip structure | `notebooks/`, `modules/`, `reports/`, `features/` |
| Report | PDF: EDA, pipeline design, experiments, comparisons, analysis, **task distribution table with each member's contribution %** |
| Teamwork evidence | Meeting minutes, photos, videos |
| Progress reports | On the instructor's schedule. Phuc compiles them from each owner's update |
| Submission | The Google Drive folder shared by the instructor |
| Bonus +5% | A deep learning pipeline compared against the traditional one |
| Bonus +5% | Public GitHub repo with a full README (see §8) |

**Grading:** Traditional pipeline 40% · Analysis & experiments 25% · Report 20% · Deliverables 10% · Collaboration 5% · (+5% DL, +5% GitHub)

> ⚠️ **Individual grade = Group grade × Contribution %.** Contribution is **100% for each of the 4 members**. The workload stays balanced and documented, so every task has a named owner.

---

## 2. Scope and datasets

All **3 tasks**, one owner each. The **DL bonus is T1 only**: T2/T3 fine-tuning needs long GPU runs that Colab can cut off.

Each task has a **minimum** (must ship) and a **full** version. Build the minimum first.

| Task | Minimum (must ship) | Full |
|---|---|---|
| T1 Tabular | EDA. Impute + encode + {MinMax (with `feature_range`), Standard} × PCA {off, 90%, 95%} × {LR, SVM, RF}, 5-fold CV. **MLP vs best traditional** | Feature-range variants, extra imputers |
| T2 Text | EDA (word counts, length distribution, top words). TF-IDF (1–2 gram) **and** one deep embedding (e.g. `all-MiniLM-L6-v2` via sentence-transformers) saved to `.npy`. {NB, LR, SVM}. **Traditional vs modern comparison** | BoW, Word2Vec/GloVe, stopword on/off |
| T3 Image | EDA (sizes, channels, class distribution, samples per class). **2 backbones** (ResNet-50, EfficientNet-B0) → `.npy`. {LR, SVM, RF}. **Backbone comparison** | ViT backbone, resize variants, HOG+PCA baseline |

NB runs only on non-negative features (TF-IDF / BoW).

**Dataset rules**
- A different dataset for each task. Justify each choice in the report.
- Per the instructor, the dataset is the team's choice and may match another team's. The **preprocessing must be solid and must not duplicate another team's**.
- T1 needs **missing values** and **categorical columns**. T2 needs several classes or topics. T3 needs enough images and diversity at a size Colab can handle. All must be large enough to matter.
- A **direct public download link** with no API key.
- The owner verifies the download in Colab, then keeps or swaps the draft choice in [`reports/datasets.md`](reports/datasets.md).
- Each notebook runs in **≤30 min** on free Colab; subsample if needed and say so in the report.

**Draft choices** (owners confirm or swap; details in [`reports/datasets.md`](reports/datasets.md))
- T1: UCI Bank Marketing (swap: UCI Adult)
- T2: AG News (swap: 20 Newsgroups)
- T3: EuroSAT RGB (swap: Oxford-IIIT Pet)

---

## 3. Roles

| Member | Owns | Reviews |
|---|---|---|
| **Phuc** (lead, co-owner of all tasks) | Repo skeleton, `modules/common/`, README, report assembly, minutes, contribution log, tag, zip, submission | All PRs, all report sections |
| **Khanh** | T1 Tabular + MLP bonus, T1 report section | T3 |
| **Quang** | T2 Text, T2 report section | T1 |
| **Minh** | T3 Image, T3 report section | T2 |

---

## 4. Repository structure

`[zip]` marks the folders that go into the submission zip.

```
machine-learning-261/
├── README.md
├── WORKFLOW.md
├── requirements.txt           # only extras that Colab lacks
├── configs/                   # tabular.yaml, text.yaml, image.yaml
├── notebooks/          [zip]  # task1_tabular, task2_text, task3_image (.ipynb)
├── modules/            [zip]
│   ├── common/                # config, download, metrics, plots, runner
│   ├── tabular/
│   ├── text/
│   └── image/
├── features/           [zip]  # small .npy/.h5 files + LINKS.md
└── reports/            [zip]
    ├── figures/
    ├── results/               # one CSV per task
    ├── meetings/              # minutes and evidence
    ├── datasets.md
    ├── contribution_log.md
    └── report.pdf
```

The handout PDF stays out of the repo (listed in `.gitignore`). The zip must also be self-contained enough to read: if the notebooks need `configs/`, include it too.

**Notebook pattern:** install extras → `git clone` this repo **at tag `v1.0-submission`** → import `modules/` → download data from a public URL → EDA → run configs → results tables and figures → save features. During development, clone your branch instead; switch to the tag at code freeze.

---

## 5. Shared pipeline contract

```python
# modules/<task>/pipeline.py
def load_data(cfg: dict) -> tuple          # X_train, X_test, y_train, y_test
def extract_features(cfg: dict, X) -> np.ndarray   # saves to features/<task>/<name>.npy
def build_pipeline(cfg: dict) -> sklearn.pipeline.Pipeline
```

`modules/common/runner.py` runs a config grid for any task.

Example (`configs/tabular.yaml`):
```yaml
seed: 42
cv: 5
imputer: {num: median, cat: most_frequent}
encoder: onehot
scaler: {type: minmax, feature_range: [0, 1]}   # or {type: standard}
pca: {enabled: true, variance: 0.95}
model: {type: svm, params: {C: [0.1, 1, 10], kernel: [rbf, linear]}}
```

`configs/text.yaml` also sets stopword removal, tokenizer, max length/padding, embedding choice and classifier. `configs/image.yaml` sets resize dimensions, backbone and classifier.

**No data leakage**
- Split train/test **once**: the dataset's official test split if it has one, otherwise stratified with seed 42.
- Every fitted step (imputer, encoder, scaler, PCA, TF-IDF) lives inside the sklearn `Pipeline`.
- Choose hyperparameters by CV on train only. Score the test set once per final config, and never pick anything using it.

**Evaluation:** accuracy, precision, recall, F1 (macro and weighted), training time → `reports/results/<task>.csv`, one row per config. Confusion matrices → `reports/figures/`. Every results table in the report comes from these files.

---

## 6. Timeline

| When | Milestone | Who |
|---|---|---|
| Sat 28, by 15:00 | Sync #1 (minutes + screenshot). Collect full names, IDs, emails. Datasets confirmed or swapped, downloads verified in Colab | All |
| Sat 28, by 20:00 | Skeleton + `common/` on `main`. EDA section done in each notebook | Phuc / owners |
| Sat 28, by 24:00 | Each task's minimum pipeline runs end-to-end on a subsample | Owners |
| **Sun 29, 18:00** | **Triage checkpoint** (sync #2): a task without a full-data minimum run drops its full-version items, and others help | All |
| Sun 29, by 22:00 | Experiment grids, results CSVs and features done. Report sections drafted | Owners |
| Mon 30, by 09:00 | Code freeze, tag `v1.0-submission`, fresh-runtime `Run all` for all 3 notebooks | Phuc + owners |
| Mon 30, by 12:00 | PDF report, contribution table agreed (sync #3), zip built, **submitted** | Phuc + all |

---

## 7. Collaboration rules

- **Branches:** `t1/…`, `t2/…`, `t3/…`, `common/…`, merged to `main` through small PRs with one reviewer (§3). Reviewers answer within **2 hours** during working hours. `main` has no branch protection, so this is a team agreement.
- **Commits:** small, with descriptive messages. History is also contribution evidence.
- **Never commit:** datasets, `.npy`/`.h5` files over 50 MB, or API keys. Large features go to a GitHub Release asset, linked from `features/LINKS.md` and downloaded by the notebook.
- **Reproducibility:** seed 42. Use Colab's preinstalled libraries; pin only the extras we install. Test on a fresh Colab runtime.
- **Meetings:** short sync each day (28, 29, 30 Nov). Minutes and a screenshot in `reports/meetings/YYYY-MM-DD.md`.
- **Contribution log:** each member records their tasks and hours daily in `reports/contribution_log.md`. It is the source for the final contribution table.
- Record only work and meetings that actually happened.

---

## 8. Definition of done

- [ ] Each notebook passes `Run all` on a fresh Colab runtime, cloning the tag
- [ ] No Drive mounting; all data comes from public links
- [ ] Each task meets its minimum in §2, with EDA, a configurable pipeline, its required comparison and an evaluation table
- [ ] Every report table is backed by a results CSV
- [ ] Features saved as `.npy`/`.h5`, attached or listed in `features/LINKS.md`
- [ ] MLP vs traditional comparison on T1 (bonus)
- [ ] PDF report with figures, tables, analysis, and the task distribution + contribution % table
- [ ] README has course name, code, semester, academic year; instructor; members (full name, student ID, email); objectives; run guide (libraries, data download); folder structure; report and Colab links
- [ ] Zip has `notebooks/ modules/ reports/ features/`
- [ ] Meeting evidence collected
- [ ] Submitted to the instructor's Drive folder

---

## 9. Open items

- [ ] Datasets: each owner confirms or swaps the draft (§2)
- [ ] Member full names, student IDs, emails

Decided: course code CO3117 · submission 30 Nov 23:59 GMT+7 · contribution 100% each · 4 members (instructor approved) · all 3 tasks, one owner each · DL bonus on T1 only · handout PDF kept out of the repo.

---

## 10. Changes from v0.2

- Timeline rebuilt for 28–30 Nov, with a triage checkpoint
- Minimum/full version and required comparison defined per task; image HOG baseline is now optional
- Added the no-leakage rule and the missing text config options
- Notebooks clone a fixed tag
- Pin only extra libraries, not Colab's stack
- Corrected: `main` is not branch-protected
- Added `reports/results/` and `features/LINKS.md`; marked zip folders
- Daily syncs replace the weekly sync
- Added the course code, submission time, contribution percentages and the instructor's dataset guidance
