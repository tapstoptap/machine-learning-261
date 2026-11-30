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
| Nguyen Minh Phuc | 2453005 | phuc.nguyen2453005@hcmut.edu.vn | Lead, shared modules, report |
| Nguyễn Cáp Quốc Khánh | 2452500 | khanh.nguyen2962452500@hcmut.edu.vn | T1 Tabular |
| Nguyễn Minh Quang | 2453052 | quang.nguyencomeng24@hcmut.edu.vn | T2 Text |
| Hoang Trong Huy Minh | 2452743 | minh.hoangtrong1101@hcmut.edu.vn | T3 Image |

## Objectives
- Build configurable traditional machine learning pipelines for tabular, text and image data: EDA, preprocessing, feature extraction, training and evaluation.
- Compare configurations and explain the results.
- Compare a deep learning model (MLP) with the traditional pipeline on the tabular task.

## Running the notebooks
1. Open a notebook from `notebooks/` in Google Colab.
2. Choose **Runtime → Run all**.

Each notebook installs any extra libraries, downloads its data from a public link and writes its results. No cloud drive mounting is needed.

**Libraries:** Colab's preinstalled Python stack (NumPy, pandas, scikit-learn, Matplotlib, PyYAML, PyTorch, torchvision, Pillow). The text notebook also installs `sentence-transformers` and `pyarrow`.

**Data downloads (automatic):** [UCI Bank Marketing](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip), AG News [train](https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet) and [test](https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet), [EuroSAT RGB](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip).

**Runtimes:** T1 and T2 run on CPU; use a T4 GPU for T3. Feature files are listed in [features/LINKS.md](features/LINKS.md).

| Task | Dataset | Notebook | Colab link |
|---|---|---|---|
| T1 Tabular | UCI Bank Marketing | [task1_tabular.ipynb](notebooks/task1_tabular.ipynb) | [Colab](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task1_tabular.ipynb) |
| T2 Text | AG News | [notebooks/task2_text.ipynb](notebooks/task2_text.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task2_text.ipynb) |
| T3 Image | EuroSAT RGB (`27,000` images, 10 classes) | [task3_image.ipynb](notebooks/task3_image.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task3_image.ipynb) |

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
PDF report: [reports/report.pdf](reports/report.pdf) (task sections: [tabular](reports/tabular_report.md), [text](reports/t2_text.md), [image](reports/image_report.md))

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

T1 primary artifacts are from a full-data Colab run (experiment time 19.14
minutes, scikit-learn 1.6.1, no subsampling); see
[Colab evidence](reports/results/tabular_colab_validation.json). A fresh run of
the `v1.0-submission` code reproduced the metrics.

---

## Task 2 - Text Classification (`AG News`) Architecture & Reproduction Guide

Task 2 classifies AG News articles into four topics: **World**, **Sports**, **Business**, and **Sci/Tech**. It compares traditional **TF-IDF** features with **frozen `all-MiniLM-L6-v2` embeddings** using Logistic Regression and Linear SVM on the same articles and folds. Multinomial Naive Bayes is also evaluated with nonnegative TF-IDF features.

### 1. Task 2 Directory & Module Structure

```text
configs/
  text.yaml                    # Dataset, cleaning, seed, CV, and report/smoke sample sizes
  text_tfidf.yaml              # N-gram and stopword variants, vectorizer, and classifier grids
  text_embeddings.yaml         # MiniLM model, encoding settings, and LR/SVM grids
notebooks/
  task2_text.ipynb             # Colab front-end from download and EDA to evaluation and export
modules/text/
  data.py                     # Public Parquet download, split validation, and stratified sampling
  cleaning.py                 # Deterministic entity, markup, backslash, and wire-tag cleaning
  tfidf.py                    # Fold-local vectorization and classifier selection
  embeddings.py               # Frozen encoding, .npy persistence, cache validation, and CV
  pipeline.py                 # Shared template entry points
features/text/
  ag_news_minilm_train.npy     # float32, 20,000 x 384
  ag_news_minilm_test.npy      # float32, 7,600 x 384
  ag_news_minilm_metadata.json # Dataset hashes, split order, preprocessing, and encoder settings
reports/
  t2_text.md                  # Full Task 2 report
  t2_ag_news_survey.md          # Original dataset audit
  results/text*.csv            # Final metrics, CV selection, and exact-overlap sensitivity
  figures/text_*.png           # EDA, comparison chart, and confusion matrices
```

### 2. End-to-End Pipeline Flow & Evaluation Safeguards

```text
Public AG News train and test Parquet files
  -> 20,000 stratified training articles (from 120,000) and all 7,600 official test articles
  -> Deterministic cleaning and training-set EDA
     |-- TF-IDF fitted inside each CV fold -> Logistic Regression / Linear SVM / Naive Bayes
     |-- Frozen MiniLM saved and reloaded -> Logistic Regression / Linear SVM
  -> Select by macro-F1 in shared 5-fold stratified CV on training data
  -> Refit the best configuration per representation and classifier, then score the official test
  -> Export CSVs, figures, and MiniLM arrays with metadata
```

- **Shared data protocol:** Both representations use the same ordered source row IDs, labels, and stratified folds. The report profile uses seed `42`, with `5,000` training and `1,900` test articles per class.
- **EDA and cleaning:** The notebook summarizes class counts, word and character lengths, and frequent words in the training set. The configurable cleaner repairs formatting artifacts and strips wire-service tags before feature extraction.
- **Evaluation safeguards:** The TF-IDF vocabulary and IDF weights are fitted on the training portion of each CV fold. MiniLM weights stay frozen, and its embeddings are validated and reloaded before classifier fitting. Hyperparameters are selected using training CV scores.
- **Exact-text overlap:** After cleaning, `10` test articles match training text. Re-scoring on the other `7,590` articles preserves the test ranking and changes macro-F1 by at most `0.000146`. A post-run audit also found `17` duplicate text groups crossing CV fold boundaries. The published CV scores use the original stratified folds.

### 3. Configuring Experiments via YAML

| File and key | Settings used or available |
|---|---|
| [`text.yaml`](configs/text.yaml) `data.train_size`, `data.test_size`, `smoke.data` | Report uses `20000` / `null` (all official test rows). Smoke uses `400` / `200`. |
| `text.yaml` `cleaning.*` | Switch entity repair, HTML tag stripping, backslash normalization, possessive repair, and wire-tag removal. |
| [`text_tfidf.yaml`](configs/text_tfidf.yaml) `tfidf.*`, `grid` | Unigrams `[1, 1]` or unigrams plus bigrams `[1, 2]`, English stopwords on or off, `min_df = 2`, `max_df = 0.95`, and sublinear term frequency. |
| [`text_embeddings.yaml`](configs/text_embeddings.yaml) `embeddings.*`, `grid` | `sentence-transformers/all-MiniLM-L6-v2`, batch size `64`, maximum `256` tokens, device `auto`, and `float32` output without L2 normalization. |
| Classifier grids in both files | Logistic Regression and Linear SVM search `C` in `{0.1, 1.0, 10.0}`. TF-IDF also supports Multinomial Naive Bayes with `alpha` in `{0.1, 0.5, 1.0}`. |

The two grids produce **12 TF-IDF configurations and 2 MiniLM configurations**. Each configuration selects its hyperparameters by training CV. The official test table covers the **five** selected representation and classifier pairs.

### 4. How to Reproduce Task 2

#### Option A - Google Colab

1. Open [Task 2 in Colab](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task2_text.ipynb). A CPU runtime is sufficient.
2. In the owner settings, keep `TASK = "text"`, `REPO_REF = "v1.0-submission"`, `SEED = 42`, `CV_FOLDS = 5`, and `USE_FAKE_ENCODER = False`. Use `PROFILE = "report"` for the reported scores or `PROFILE = "smoke"` for a quick check. Smoke outputs use the `text_smoke` prefix.
3. Select **Runtime > Restart session and run all** in a fresh runtime. The notebook clones the submission tag, installs its dependencies, and downloads both AG News files directly. The default report run can reuse validated arrays in `features/text/`. Set `FORCE_REEXTRACT = True` to measure a fresh embedding extraction.
4. The final section writes `outputs_text.zip` in the cloned repository for the report profile. Set `DOWNLOAD_OUTPUTS = True` before running to download the ZIP automatically.

#### Option B - Local JupyterLab

Run these commands from the repository root:

```bash
python -m pip install jupyterlab numpy pandas scikit-learn matplotlib PyYAML pyarrow torch sentence-transformers
python -m jupyterlab
```

Open [`notebooks/task2_text.ipynb`](notebooks/task2_text.ipynb), select the kernel for that environment, and run all cells. The notebook uses the local checkout. Start with the smoke profile to verify the environment.

### 5. Headline Task 2 Results (`seed=42`, `20,000` Train / `7,600` Test)

| Representation | Classifier | 5-Fold CV Macro-F1 | Test Macro-F1 | Test Accuracy |
|---|---|---:|---:|---:|
| **TF-IDF** | **Linear SVM** | **90.45%** | **89.66%** | **89.68%** |
| TF-IDF | Multinomial Naive Bayes | 90.21% | 89.62% | 89.66% |
| TF-IDF | Logistic Regression | 90.27% | 89.23% | 89.26% |
| Frozen MiniLM | Linear SVM | 89.30% | 88.74% | 88.76% |
| Frozen MiniLM | Logistic Regression | 89.04% | 88.55% | 88.57% |

TF-IDF had higher test macro-F1 with both matched classifiers. TF-IDF + Linear SVM and TF-IDF + Naive Bayes were close, with a test macro-F1 gap of about `0.035` percentage points. Full MiniLM encoding took `819.08 s` on CPU in the first report run. Both MiniLM classifiers share those embeddings.

See the [T2 report](reports/t2_text.md), [final results](reports/results/text.csv), [CV selection table](reports/results/text_cv_selection.csv), [overlap sensitivity results](reports/results/text_overlap_sensitivity.csv), and [feature file inventory](features/LINKS.md).

---

## Task 3 — Image Classification (`EuroSAT RGB`) Architecture & Reproduction Guide

Task 3 implements a complete, leakage-free **Traditional Machine Learning Pipeline for Satellite Imagery** on **EuroSAT RGB** (`27,000` Sentinel-2 `64×64` RGB tiles across `10` land-cover classes), comparing classical handcrafted gradient descriptors (**Dalal–Triggs `HOG`**) against frozen pretrained **CNN** (`ResNet-50`, `EfficientNet-B0`) and **Vision Transformer** (`ViT-B/16`) feature extractors paired with configurable scaling, `PCA`, and traditional classifiers (`LogisticRegression`, `LinearSVC`, `RBF-SVM`, `RandomForest`).

### 1. Task 3 Directory & Module Structure

```text
machine-learning-261/
├── configs/
│   ├── image.yaml                   # Main 9-config grid: {ResNet-50, EfficientNet-B0, ViT-B/16} x {LR, LinearSVC, RF}
│   └── image_ablation.yaml          # 9 controlled ablations: HOG baseline, resize (64/128/224), MinMax, PCA, RBF-SVM
├── notebooks/
│   └── task3_image.ipynb            # Self-contained Colab front-end (T4 GPU metadata pre-configured, no Drive mount)
├── modules/
│   ├── common/                      # Shared team utilities: config.py, download.py, features.py, metrics.py, plots.py, runner.py
│   └── image/
│       ├── __init__.py              # Exports load_data, extract_features, build_pipeline
│       ├── data.py                  # Zenodo downloader, deterministic 27k indexer, single stratified 80/20 split (seed=42)
│       ├── eda.py                   # Threaded single-pass 27k audit (dimensions, MD5 duplicates, per-class RGB vs ImageNet)
│       ├── features.py              # GPU batch resize/normalize + ResNet-50 / EfficientNet-B0 / ViT-B/16 / HOG -> .npy cache
│       ├── pipeline.py              # Shared contract: load_data(cfg), extract_features(cfg, X), build_pipeline(cfg)
│       └── experiments.py           # Controlled ablation runner, 3-panel summary plots, error analysis, and CLI entrypoint
├── features/
│   ├── LINKS.md                     # Shapes, byte sizes, and release asset index for all 12 .npy feature files
│   └── image/
│       ├── manifest.json            # Tracked provenance: shapes, extraction wall-clock times, SHA-256 split-order digests
│       └── *.npy                    # Local/Colab float32 embeddings (>50 MB files excluded from Git via .gitignore)
└── reports/
    ├── image_report.md              # Full Task 3 scientific report section (EDA, pipeline, tables, analysis, limitations)
    ├── results/
    │   ├── image.csv                # Main 9-config 5-fold CV & held-out test metrics
    │   ├── image_ablation.csv       # 9 controlled ablation metrics & retained PCA component counts
    │   ├── image_eda_summary.json   # Structural audit (27,000 images, 0 corrupted, 0 exact duplicates)
    │   ├── image_eda_rgb_stats.csv  # Per-class RGB mean/std reflectance table
    │   └── image_confused_pairs.csv # Ranked held-out test misclassified class pairs
    └── figures/
        ├── image_eda_*.png          # Class distribution, RGB spectral profile, 10x5 class sample grid
        ├── image_comparison.png     # Ranked CV Macro-F1 bar chart
        ├── image_backbone_comparison.png # ResNet-50 vs EfficientNet-B0 vs ViT-B/16 across classifiers
        ├── image_ablation_summary.png    # 3-panel HOG/CNN/ViT, resize (64/128/224), and Scaler/PCA/RBF-SVM chart
        ├── image_error_analysis.png      # Visual gallery of misclassified Sentinel-2 test tiles
        └── image_*cm_*.png          # Confusion matrices for every main and ablation configuration
```

### 2. End-to-End Pipeline Flow & Leakage Safeguards

```text
Zenodo Public ZIP (94.66 MB) ──► Deterministic 27,000-row Index (data.py)
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
        27k Archive & RGB EDA (eda.py)       Single Stratified 80/20 Split (seed=42)
        reports/figures/image_eda_*.png      21,600 Train  |  5,400 Held-Out Test
                                                           │
                                                           ▼
                                       Frozen Feature Extraction (features.py)
                                       ResNet-50 (2048-d) | EfficientNet-B0 (1280-d)
                                       ViT-B/16  (768-d)  | Dalal-Triggs HOG (1764-d)
                                                           │
                                                           ▼
                                       Saved float32 .npy + SHA-256 manifest.json
                                                           │
                                                           ▼
                                    5-Fold Stratified CV on X_train ONLY (pipeline.py)
                                    [ StandardScaler / MinMaxScaler ]
                                            ──► [ PCA (None / 90% / 95%) ]
                                                    ──► [ LR / LinearSVC / RBF-SVM / RF ]
                                                           │
                                                           ▼
                                    Select Best Hyperparameters by cv_f1_macro
                                    Refit on X_train ──► Evaluate Once on X_test
```

- **Zero Data Leakage:** The `21,600 / 5,400` stratified split (`seed=42`) happens once in `modules/image/data.py`. Every cached `.npy` array verifies a SHA-256 hash of its ordered relative file paths (`6d2807eb5e4a691a` train / `5dab0f306f2e0922` test) before loading. Every fitted step (`StandardScaler`, `MinMaxScaler`, `PCA`, and classifier hyperparameters) lives inside an `sklearn.pipeline.Pipeline` fitted exclusively inside `X_train` cross-validation folds.
- **No Extra Dependencies Required:** Vectorized Dalal–Triggs `HOG` (`8×8` cells, `9` orientation bins, `2×2` L2-Hys blocks) and GPU antialiased bilinear resizing are implemented directly in PyTorch/NumPy, so Google Colab's default Python stack runs Task 3 with **zero extra `pip` packages**.

### 3. Configuring Experiments via YAML

All techniques and hyperparameters are switchable via [configs/image.yaml](configs/image.yaml) and [configs/image_ablation.yaml](configs/image_ablation.yaml) without modifying Python source code:

| YAML Key | Supported Values | Description |
|---|---|---|
| `subsample` | `null` or `int` (e.g., `500`) | Stratified subsample of `X_train` (`null` uses all `21,600` training images) |
| `feature.backbone` | `resnet50`, `efficientnet_b0`, `vit_b_16`, `hog` | Frozen pretrained deep trunk or classical handcrafted descriptor |
| `feature.resize` | `64`, `128`, `224` | Spatial target size before feature extraction (`vit_b_16` requires `224`) |
| `feature.normalize` | `imagenet`, `none` | Channel normalization prior to frozen neural backbones |
| `scaler` | `{type: standard}`, `{type: minmax, feature_range: [-1, 1]}`, `{type: none}` | Fold-internal feature scaling |
| `pca.variance` | `null`, `0.90`, `0.95`, or `int` | Fold-internal `PCA` variance retention ratio or fixed component count |
| `model.type` | `lr`, `svm`, `rbf_svm`, `rf` | Downstream classifier (`LogisticRegression`, `LinearSVC`, `SVC(kernel='rbf')`, `RandomForest`) |
| `model.params` | Dict of lists (e.g., `{C: [0.003, 0.01, 0.1]}`) | Hyperparameter candidates searched via 5-fold Stratified CV (`cv_f1_macro`) |

### 4. How to Reproduce Task 3

#### Option A — Google Colab (`Runtime → Run all`, Recommended)
1. Click the Colab badge: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task3_image.ipynb)
2. Verify in the top-right corner (or `Runtime → Change runtime type`) that **`T4 GPU`** is attached. *(If reconnecting from an earlier CPU session, click `Runtime → Disconnect and delete runtime` first.)*
3. Click **`Runtime → Run all`**.
   - Streams `EuroSAT_RGB.zip` (`94.66 MB`) directly from Zenodo (no Google Drive mount).
   - Audits all `27,000` images, extracts `.npy` features on GPU (`~2 min` total across all backbones), runs the 9-config main CV grid + 9 controlled ablations, and generates all CSVs and figures inside **~15–20 minutes**.
   - *CPU Safety Fallback:* If free Colab GPU quota is unavailable, `use_release_cache: auto` automatically downloads the full `27,000`-image `.npy` embeddings from the [t3-features-v1 GitHub Release](https://github.com/tapstoptap/machine-learning-261/releases/tag/t3-features-v1) so `Run all` still reproduces the exact full-dataset results cleanly.

#### Option B — Local Command Line (`Python 3.10+` with PyTorch & scikit-learn)
Install standard scientific packages if not already present (`pip install numpy pandas scikit-learn matplotlib Pillow PyYAML torch torchvision`), then run from the repository root:

```bash
# Full 27,000-image reproduction (EDA + all .npy extractions + 9 main configs + 9 ablations + error analysis)
python -m modules.image.experiments

# Main 9-config grid only (skip ablations)
python -m modules.image.experiments --skip-ablations

# Fast 20-second end-to-end smoke check on a stratified subsample
python -m modules.image.experiments --subsample 200 --test-subsample 100 --skip-eda --skip-ablations
```

### 5. Headline Task 3 Results Summary (`seed=42`, `21,600` Train / `5,400` Test)

| Paradigm / Configuration | Dim (`→ PCA`) | 5-Fold CV Macro-F1 | Held-Out Test Macro-F1 | Held-Out Test Acc |
|---|---|---:|---:|---:|
| `HOG (64×64) + StandardScaler + PCA(90%) + LR` *(Traditional)* | `1764 → 344` | `0.5901` | `0.5923` | `61.11%` |
| `ResNet-50 (224×224) + StandardScaler + LR` *(CNN)* | `2048` | `0.9582` | `0.9570` | `95.83%` |
| `EfficientNet-B0 (224×224) + StandardScaler + LR` *(CNN)* | `1280` | `0.9591` | `0.9580` | `95.96%` |
| `ViT-B/16 (224×224) + StandardScaler + LR` *(Main Grid #1)* | `768` | `0.9643` | `0.9663` | `96.76%` |
| **`ViT-B/16 (224×224) + StandardScaler + PCA(95%) + RBF-SVM`** *(Overall #1)* | **`768 → 423`** | **`0.9680`** | **`0.9718`** | **`97.28%`** |

Full experimental tables, fold stability statistics, per-class `HOG` behavior, and failure-mode analyses are documented in [reports/image_report.md](reports/image_report.md).
