# T2 Text Classification — AG News (TF-IDF vs. Frozen MiniLM)

- **Owner:** Nguyễn Minh Quang (2453052)
- **Notebook:** [`notebooks/task2_text.ipynb`](../notebooks/task2_text.ipynb)
- **Configs:** [`configs/text.yaml`](../configs/text.yaml), [`configs/text_tfidf.yaml`](../configs/text_tfidf.yaml), [`configs/text_embeddings.yaml`](../configs/text_embeddings.yaml)
- **Modules:** [`modules/text/cleaning.py`](../modules/text/cleaning.py), [`modules/text/data.py`](../modules/text/data.py), [`modules/text/tfidf.py`](../modules/text/tfidf.py), [`modules/text/embeddings.py`](../modules/text/embeddings.py)
- **Executed Colab Runtime:** Google Colab CPU (`Python 3.13.18`, `numpy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `torch 2.14.1+cpu`, `CPU only`)
- **Verified Commit / Ref:** timings and the first full run: `b3d6ff9` on `t2/test_colab`. A fresh-runtime `Run all` on tag `v1.0-submission` (commit `d9a7dae`) reproduced the CV selection, test and overlap metrics; it reused the committed MiniLM embeddings after cache validation.

---

## 1. Dataset Selection and Split Protocol

We selected **AG News** (`fancyzhx/ag_news`, downloaded directly from the official Hugging Face Parquet URLs via `modules/common/download.py` in [`modules/text/data.py`](../modules/text/data.py)):

- **Train Parquet:** `120,000` rows (`text`, `label`), SHA-256 `fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee`
- **Test Parquet:** `7,600` rows (`text`, `label`), SHA-256 `71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb`
- **Classes:** 4 balanced news topics (`0: World`, `1: Sports`, `2: Business`, `3: Sci/Tech`)

### Why AG News?

1. **Balanced multi-class structure and official test split:** Having 4 evenly represented classes and a canonical `7,600`-row official test split eliminates arbitrary holdout variation and keeps macro-averaged metrics directly comparable across representations.
2. **Short document lengths suited to MiniLM:** Title + description blurbs sit well below the `256`-token limit of `sentence-transformers/all-MiniLM-L6-v2`, allowing dense embedding extraction without truncation loss on the sampled preflight batch.
3. **Real-world text noise:** Raw AG News texts contain malformed numeric HTML entities, escaped markup, backslash artifacts, and wire-service dateline tags (`(Reuters)`, `(AP)`, `(AFP)`), providing concrete preprocessing decisions to design and verify.

### Sampling and Canonical Ordering (`report` profile)

- **Training subset:** `20,000` rows (`5,000` per class), sampled without replacement via `np.random.default_rng(42)` stratified by label and sorted ascending by original 0-based Parquet `row_index` (`[9, 11, 24, ..., 119995]`). Sampling `20,000` instead of all `120,000` training rows keeps frozen MiniLM extraction on a CPU Colab runtime (`819.08 s` for `27,600` total documents) comfortably within the group's 30-minute runtime budget.
- **Test split:** All `7,600` official test rows (`1,900` per class), sorted ascending by `row_index` (`0..7599`).
- **Cross-validation:** Both representations consume the exact same ordered `(split, row_index)` IDs, `int64` labels, and `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits (`4,000` validation / `16,000` training rows per fold).

---

## 2. Exploratory Data Analysis (EDA) & Text Cleaning

### Full-Train Survey vs. Report Training Subset

Our initial survey ([`reports/t2_ag_news_survey.md`](t2_ag_news_survey.md)) on the full `120,000`-row raw training Parquet found `0` missing/blank rows and `0` exact raw duplicates, alongside widespread formatting artifacts (`#39;` in `29,696` rows, backslashes in `13,146` rows, HTML entities in `5,243` rows, `(Reuters)` in `12,801` rows, and `(AP)` in `8,290` rows).

On the **cleaned `20,000`-row report training subset** (`seed = 42`):

- **Class balance:** Exactly `5,000` documents (`25.00%`) per class (`World`, `Sports`, `Business`, `Sci/Tech`), matching the balanced test split (`1,900` per class).
- **Cleaned length distribution:**

<!-- caption: Cleaned length distribution -->

| Metric | Mean | Std | Min | 5% | 25% | Median (50%) | 75% | 95% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Words** | 37.28 | 10.02 | 8 | 23 | 31 | 37 | 42 | 52 | 147 |
| **Characters** | 228.99 | 59.80 | 46 | 142 | 193 | 227 | 258 | 314 | 934 |

- **Frequent non-stopword tokens (cleaned train):** Top tokens overall include `new` (`3,609`), `said` (`3,478`), `year` (`1,656`), `quot` (`1,560`), `world` (`1,431`), `wednesday` (`1,338`), `oil` (`1,297`), `monday` (`1,262`), `thursday` (`1,253`), and `company` (`1,241`). Per-class top terms align closely with topic semantics: `iraq`/`president`/`killed`/`minister` (`World`), `game`/`season`/`win`/`team` (`Sports`), `oil`/`prices`/`company`/`percent` (`Business`), and `microsoft`/`software`/`internet`/`space` (`Sci/Tech`).

![AG News Train Class Counts](figures/text_eda_classes.png)

![AG News Train Word and Character Length Distributions](figures/text_eda_lengths.png)

![AG News Top 20 Non-Stopword Tokens](figures/text_eda_top_words.png)

### Cleaning Pipeline Decisions (`modules/text/cleaning.py`)

Cleaning modified `12,006 / 20,000` (`60.03%`) rows in the report training set. Every step is deterministic and controlled by [`configs/text.yaml`](../configs/text.yaml):

1. **Malformed entity repair (`repair_entities: true`):** Converts missing-ampersand numeric entities (`#39;`, `#36;`) via `(?<!&)#(\d+);` -> `&#\1;` before running `html.unescape()`.
2. **Narrowed HTML tag stripping (`strip_html_tags: true`):** Removes valid closing/self-closing tags and attribute-bearing HTML tags (`<strong>`, `<FONT ...>`) while preserving literal comparisons (`"Compare x<y and z>w carefully"`) and angle-bracketed stock tickers (`<MSFT.O>`).
3. **Backslash normalization (`fix_backslashes: true`):** Unescapes `\$`, `\'`, `\"` directly (`\$1bn` -> `$1bn`) and replaces remaining backslashes (`dwindling\band` -> `dwindling band`) with spaces.
4. **Spaced possessive repair (`fix_possessives: true`):** Joins separated `'s` tokens (`Corp. 's` -> `Corp.'s`).
5. **Wire-tag removal (`strip_source_tags: true`):** Removes parenthesized wire tags `(Reuters)`, `(AP)`, `(AFP)` and capitalized wire lead prefixes (`AP - A ...`, `(Reuters) Reuters - ...`) to prevent models from exploiting publisher-class skew, while preserving legitimate prose such as `"She enrolled in AP - a course on world history"` and `"AP-based"`.

---

## 3. Representations and Model Selection Protocol

### Traditional Representation: TF-IDF (`modules/text/tfidf.py`)

- `TfidfVectorizer` (`min_df=2`, `max_df=0.95`, `sublinear_tf=True`) is placed inside a scikit-learn `Pipeline([("tfidf", ...), ("model", ...)])` so vocabulary and IDF weights are fitted strictly on the `4/5` training portion of each CV fold.
- The TF-IDF grid searches `ngram_range` ∈ `{[1, 1], [1, 2]}` × `stop_words` ∈ `{null, "english"}` across Logistic Regression (`C ∈ {0.1, 1.0, 10.0}`), Linear SVM (`LinearSVC`, `C ∈ {0.1, 1.0, 10.0}`), and Multinomial Naive Bayes (`alpha ∈ {0.1, 0.5, 1.0}`), yielding **12 TF-IDF configurations**.

### Modern Representation: Frozen MiniLM (`modules/text/embeddings.py`)

- Uses `sentence-transformers/all-MiniLM-L6-v2` strictly as a **frozen pretrained encoder** (`eval()`, `requires_grad=False`, `batch_size=64`, `max_seq_length=256`, `normalize_embeddings=False`, `device="cpu"`).
- **Early preflight check (`1,024` stratified train rows):** Observed token lengths `min=16`, `p50=48.0`, `p95=72.0`, `max=161` tokens (`0.0%` truncation at `max_seq_length=256` on the `1,024`-row sample), output `(1024, 384)` `float32`, load time `37.9595 s` (initial HF Hub download), and encode time `33.8532 s`.
- **Persistence and reload:** Full embeddings were extracted once for the `20,000` train and `7,600` test texts (`(20000, 384)` and `(7600, 384)`, `float32`) and saved to [`features/text/ag_news_minilm_train.npy`](../features/text/ag_news_minilm_train.npy) (`30,720,128` B) and [`features/text/ag_news_minilm_test.npy`](../features/text/ag_news_minilm_test.npy) (`11,673,728` B) alongside [`features/text/ag_news_minilm_metadata.json`](../features/text/ag_news_minilm_metadata.json) (recording Parquet SHA-256 digests, ordered `row_index` and `label` hashes, cleaning parameters and code hash, and encoder identity/settings). Before classifier training, `emb_mod.load_data()` reloads both `.npy` arrays, verifies `np.isfinite(...).all()` and cache metadata integrity, and asserts exact row/label/fold alignment with TF-IDF.
- **2 MiniLM configurations:** Logistic Regression (`C ∈ {0.1, 1.0, 10.0}`) and Linear SVM (`C ∈ {0.1, 1.0, 10.0}`). Multinomial Naive Bayes is excluded for MiniLM because dense embeddings contain negative values.

### Train-Only CV Selection (`reports/results/text_cv_selection.csv`)

All **14 configurations** were evaluated using 5-fold cross-validation on the training subset, with macro-F1 as the selection metric in `run_train_cv()`. The official test split was reserved for final scoring.

The folds were stratified by class. A post-run audit identified 17 groups of identical cleaned texts that crossed a fold's training and validation boundary, affecting 34 validation examples across the five folds. Separately, 10 official test examples matched cleaned training texts. Section 5 reports the test sensitivity check. The CV scores below come from the original folds and have yet to be verified with folds grouped by cleaned text.

<!-- caption: Training cross-validation of all configurations -->

| Rank | Representation | Classifier | `ngram_range` | `stop_words` | Best Params | CV Macro-F1 | CV Search Time (s) |
|---:|---|---|---|---|---|---:|---:|
| 1 | `tfidf` | `svm` | `[1, 2]` | `"english"` | `{"model__C": 1.0}` | 0.904536 | 34.7357 |
| 2 | `tfidf` | `lr` | `[1, 2]` | `"english"` | `{"model__C": 1.0}` | 0.902714 | 55.0761 |
| 3 | `tfidf` | `svm` | `[1, 2]` | `null` | `{"model__C": 1.0}` | 0.902236 | 51.7916 |
| 4 | `tfidf` | `nb` | `[1, 2]` | `"english"` | `{"model__alpha": 0.5}` | 0.902083 | 22.4482 |
| 5 | `tfidf` | `svm` | `[1, 1]` | `"english"` | `{"model__C": 0.1}` | 0.901312 | 18.3044 |
| 6 | `tfidf` | `lr` | `[1, 1]` | `"english"` | `{"model__C": 1.0}` | 0.899868 | 28.6805 |
| 7 | `tfidf` | `lr` | `[1, 2]` | `null` | `{"model__C": 10.0}` | 0.898453 | 82.2037 |
| 8 | `tfidf` | `nb` | `[1, 1]` | `"english"` | `{"model__alpha": 0.5}` | 0.898041 | 12.3036 |
| 9 | `tfidf` | `svm` | `[1, 1]` | `null` | `{"model__C": 0.1}` | 0.897870 | 22.7808 |
| 10 | `tfidf` | `nb` | `[1, 1]` | `null` | `{"model__alpha": 0.5}` | 0.897482 | 12.9682 |
| 11 | `tfidf` | `nb` | `[1, 2]` | `null` | `{"model__alpha": 0.1}` | 0.896199 | 29.4086 |
| 12 | `tfidf` | `lr` | `[1, 1]` | `null` | `{"model__C": 1.0}` | 0.895903 | 35.8229 |
| 13 | `minilm` | `svm` | `n/a` | `n/a` | `{"model__C": 1.0}` | 0.892969 | 52.0215 |
| 14 | `minilm` | `lr` | `n/a` | `n/a` | `{"model__C": 1.0}` | 0.890391 | 24.2622 |

Across all three TF-IDF classifiers, `[1, 2]` (unigrams + bigrams) with English stopwords removed ranked #1 on train CV.

---

## 4. Official Test Results and Timing Comparison (`reports/results/text.csv`)

The best train-CV configuration for each `(representation, classifier)` pair (`5` models total) was refitted on the `20,000` training examples and evaluated once on the `7,600` official test examples:

<!-- caption: Official test results -->

| Config ID | Representation | Classifier | Selected Features / Params | CV Macro-F1 | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test Macro-F1 | Test Weighted-F1 |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `tfidf` | `lr` | `[1, 2]`, `"english"`, `C=1.0` | 0.902714 | 0.892632 | 0.892259 | 0.892632 | 0.892319 | 0.892319 |
| 2 | `minilm` | `lr` | `384-d float32`, `C=1.0` | 0.890391 | 0.885658 | 0.885578 | 0.885658 | 0.885542 | 0.885542 |
| 3 | `tfidf` | `svm` | `[1, 2]`, `"english"`, `C=1.0` | 0.904536 | 0.896842 | 0.896659 | 0.896842 | 0.896570 | 0.896570 |
| 4 | `tfidf` | `nb` | `[1, 2]`, `"english"`, `alpha=0.5` | 0.902083 | 0.896579 | 0.896220 | 0.896579 | 0.896219 | 0.896219 |
| 5 | `minilm` | `svm` | `384-d float32`, `C=1.0` | 0.892969 | 0.887632 | 0.887512 | 0.887632 | 0.887441 | 0.887441 |

![Test Macro-F1 Comparison](figures/text_comparison.png)

### Controlled Comparison: TF-IDF vs. Frozen MiniLM

- **Logistic Regression (`lr`):** `TF-IDF + LR` achieved `0.892319` test macro-F1 (`0.902714` CV) compared with `0.885542` test macro-F1 (`0.890391` CV) for `MiniLM + LR` (`+0.006777` test macro-F1 in favor of TF-IDF).
- **Linear SVM (`svm`):** `TF-IDF + SVM` achieved `0.896570` test macro-F1 (`0.904536` CV) compared with `0.887441` test macro-F1 (`0.892969` CV) for `MiniLM + SVM` (`+0.009129` test macro-F1 in favor of TF-IDF).
- **TF-IDF + SVM vs. TF-IDF + NB:** `TF-IDF + SVM` (`0.896570`) and `TF-IDF + NB` (`0.896219`) differ by only `0.000351` macro-F1 on the `7,600`-row test set (`784` vs. `786` misclassifications), which is virtually tied; without paired statistical testing or multi-seed resampling, small differences of this magnitude should not be over-interpreted as statistically significant.
- **Possible explanation for the TF-IDF advantage:** The training EDA shows topic-specific terms such as `iraq` for World, `oil` for Business, and `microsoft` for Sci/Tech. TF-IDF preserves exact words and short phrases, which may help the classifiers use these cues. The confusion matrices also show more Business–Sci/Tech errors with the frozen MiniLM embeddings for both SVM and LR. One possibility is that task-specific lexical cues are easier for these classifiers to use in sparse TF-IDF vectors than in the frozen embeddings. The experiments establish the performance difference in this setup. Its cause remains untested.

### Measured Stage Timings (CPU Colab Runtime)

Because no single wall-clock timer wrapped the entire notebook session (including `pip install` and plotting), timings are reported separately by measured stage:

<!-- caption: Measured stage timings -->

| Stage / Model | Model Load (s) | Encode Train + Test (s) | CV Grid Search (s) | Final Refit (s) | Notes |
|---|---:|---:|---:|---:|---|
| Data download & load (`20k + 7.6k`) | — | — | — | — | `4.42 s` (notebook cell `t2-06`) |
| MiniLM preflight (`1,024` rows, CPU) | 37.9595 | 33.8532 | — | — | Initial HF Hub download + encode |
| MiniLM full extraction (`20k + 7.6k`, CPU) | 1.8897 | 819.0787 | — | — | `592.4587 s` train + `226.6200 s` test (shared once across LR & SVM) |
| `tfidf + lr` (`[1, 2]`, `"english"`) | 0.0000 | 0.0000 | 55.0761 | 6.0652 | All 12 TF-IDF CV configs combined: `406.5243 s` |
| `tfidf + svm` (`[1, 2]`, `"english"`) | 0.0000 | 0.0000 | 34.7357 | 2.1230 | Selected overall highest CV & test macro-F1 |
| `tfidf + nb` (`[1, 2]`, `"english"`) | 0.0000 | 0.0000 | 22.4482 | 1.7108 | Fastest CV search and final refit |
| `minilm + lr` (reloaded `.npy`) | 1.8897 | 819.0787 | 24.2622 | 5.8332 | Load/encode incurred once before CV |
| `minilm + svm` (reloaded `.npy`) | 1.8897 | 819.0787 | 52.0215 | 5.5185 | All 2 MiniLM CV configs combined: `76.2837 s` |

Total measured CV search across all 14 configurations was `482.8080 s` (`406.5243 s` TF-IDF + `76.2837 s` MiniLM), total final refit across the 5 selected models was `21.2507 s`, and one-time full MiniLM load + encode took `820.9684 s` on CPU.

---

## 5. Error Analysis & Overlap Sensitivity

### Confusion Matrices and the `Business`–`Sci/Tech` Overlap

All five models exhibit the same primary error structure on the `7,600`-row official test set (`1,900` per class):

<!-- caption: Errors by model -->

| Model | Total Errors | `Sports` Recall (`1`) | `Business -> Sci/Tech` (`2 -> 3`) | `Sci/Tech -> Business` (`3 -> 2`) | `Business <-> Sci/Tech` Share of All Errors |
|---|---:|---:|---:|---:|---:|
| `tfidf + lr` | 816 | 1850 / 1900 (97.37%) | 199 | 154 | 353 / 816 (43.26%) |
| `minilm + lr` | 869 | 1850 / 1900 (97.37%) | 218 | 186 | 404 / 869 (46.49%) |
| `tfidf + svm` | 784 | 1858 / 1900 (97.79%) | 195 | 146 | 341 / 784 (43.49%) |
| `tfidf + nb` | 786 | 1861 / 1900 (97.95%) | 194 | 144 | 338 / 786 (43.00%) |
| `minilm + svm` | 854 | 1857 / 1900 (97.74%) | 212 | 176 | 388 / 854 (45.43%) |

`Sports` is cleanly separated across every model (`1,850`–`1,861` correct out of `1,900`), whereas **`Business` (`2`) ↔ `Sci/Tech` (`3`) accounts for 43%–46.5% of all errors**. In AG News, earnings reports, M&A coverage, and stock movements of technology firms (e.g., Microsoft, HP, Apple, telecom operators) blend financial vocabulary (`stocks`, `quarter`, `billion`) with technology terms (`software`, `chip`, `internet`), creating genuine topical overlap. Notably, replacing TF-IDF with frozen MiniLM increased `Business <-> Sci/Tech` errors from `341` (`TF-IDF + SVM`) to `388` (`MiniLM + SVM`) and from `353` (`TF-IDF + LR`) to `404` (`MiniLM + LR`). These increases account for `47` of the `70` additional test errors with SVM and `51` of the `53` additional test errors with LR. Secondary confusions occur between `World` (`0`) and `Business` (`2`) (`99`–`121` `World -> Business` errors across models, e.g., macro-economic policy, oil, and trade stories).

<!-- caption: Confusion matrices with logistic regression -->

| TF-IDF + LR | MiniLM + LR |
|---|---|
| ![TF-IDF + LR Confusion Matrix](figures/text_cm_01_tfidf_lr.png) | ![MiniLM + LR Confusion Matrix](figures/text_cm_02_minilm_lr.png) |

<!-- caption: Confusion matrices with linear SVM, naive Bayes and MiniLM -->

| TF-IDF + SVM | TF-IDF + NB | MiniLM + SVM |
|---|---|---|
| ![TF-IDF + SVM Confusion Matrix](figures/text_cm_03_tfidf_svm.png) | ![TF-IDF + NB Confusion Matrix](figures/text_cm_04_tfidf_nb.png) | ![MiniLM + SVM Confusion Matrix](figures/text_cm_05_minilm_svm.png) |

### Exact Train/Test Overlap Sensitivity (`reports/results/text_overlap_sensitivity.csv`)

After cleaning, `10 / 7,600` (`0.13%`) test texts match an exact cleaned text in the `20,000`-row training split, leaving `7,590` non-overlapping test rows. Re-evaluating all five selected models on those `7,590` rows (purely diagnostic; never used for selection) shows negligible change:

<!-- caption: Train/test overlap sensitivity -->

| Representation | Classifier | Official Test Macro-F1 (`n=7,600`) | Non-Overlap Macro-F1 (`n=7,590`) | Delta Macro-F1 |
|---|---|---:|---:|---:|
| `tfidf` | `lr` | 0.892319 | 0.892302 | -0.000017 |
| `minilm` | `lr` | 0.885542 | 0.885515 | -0.000027 |
| `tfidf` | `svm` | 0.896570 | 0.896424 | -0.000146 |
| `tfidf` | `nb` | 0.896219 | 0.896207 | -0.000012 |
| `minilm` | `svm` | 0.887441 | 0.887417 | -0.000024 |

---

## 6. Limitations and Reproducibility

- **Subsampled training split:** Training used `20,000 / 120,000` stratified rows (`seed = 42`) to keep CPU MiniLM extraction well within Colab's 30-minute runtime target; full `120,000`-row scaling was not run.
- **Frozen encoder without fine-tuning:** `all-MiniLM-L6-v2` weights remained frozen; end-to-end transformer fine-tuning was excluded per team scope to avoid long GPU runs on free Colab.
- **Residual `quot` token artifact:** Numeric entity repair fixed `#39;` and `#36;`, but bare `quot;` (missing `&`, e.g., `quot;`) remained unescaped (`1,560` occurrences in cleaned train top words). Because both TF-IDF and MiniLM received the same cleaned text, the comparison remains fair, though stripping bare `quot;` is a clean future improvement.
- **CPU Colab execution:** Both runs used a Colab CPU runtime (`torch 2.14.1+cpu`). A GPU runtime would speed up MiniLM encoding (`819.08 s` on CPU).

### Reproducing the Report Run

1. Open [`notebooks/task2_text.ipynb`](../notebooks/task2_text.ipynb) in Google Colab (CPU or T4 GPU runtime, no Drive mount required).
2. Keep the default settings in Section 1 (`TASK = "text"`, `PROFILE = "report"`, `SEED = 42`, `CV_FOLDS = 5`, `USE_FAKE_ENCODER = False`, `REPO_REF = "v1.0-submission"`).
3. Run **Runtime -> Restart session and run all** to download the AG News Parquet files, run EDA and the MiniLM preflight, extract and validate `features/text/ag_news_minilm_{train,test}.npy`, execute 14-config train-CV selection, evaluate the 5 selected models on the `7,600` test rows, and export [`results/text.csv`](results/text.csv), [`results/text_cv_selection.csv`](results/text_cv_selection.csv), [`results/text_overlap_sensitivity.csv`](results/text_overlap_sensitivity.csv), and the 9 PNG figures under `reports/figures/`.
