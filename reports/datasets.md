# Datasets (draft, 28 Nov 2026)

Each owner **keeps or swaps** their draft by **Sat 28 Nov, 15:00** (GMT+7).

The instructor leaves the choice to the team, and using the same dataset as another team is fine. The **preprocessing must be solid and must not duplicate another team's**, so treat the ideas below as a starting point and justify your own decisions.

Figures below were checked on the downloaded files, except where marked "unverified". T1 has a user-supplied Colab experiment archive. See each task's section for its download and Colab verification status.

## T1 Tabular — owner: Khanh

**Keep: UCI Bank Marketing**, `bank-additional/bank-additional-full.csv`

Khanh's implementation retains this dataset: missing codes and mixed input types
meet T1 requirements; the imbalanced target supports macro-F1 and class-weighting
analysis. The public nested-zip download and full local run were checked.
The user completed the full-data Colab run and supplied an archive containing all
18 traditional configurations, MLP, four ablations and feature exports. Experiment
time was 19.14 minutes. Archive verification is documented in
`reports/results/tabular_colab_validation.json`; an executed .ipynb was not supplied.
- Link: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip (the CSV is inside the nested `bank-additional.zip`, separator `;`)
- 41,188 rows, 10 numeric and 10 categorical input columns, binary target `y` (36,548 `no` / 4,640 `yes`)

**Why**
- Meets both handout requirements: categorical columns, and missing values coded as `unknown` in 6 of them (10,700 rows, 26%, have at least one).
- The imbalance (about 11% `yes`) gives real material for analysis: macro F1 against accuracy, class weighting.

**Handle**
- Drop `duration`: it is only known after the call, so it leaks the target.
- No numeric column has NaN. `pdays = 999` means "not previously contacted" (39,673 rows, 96%), so add a flag and do not treat 999 as a real number.
- 12 duplicate rows.
- After excluding `duration`, identical input vectors can occur with different
  targets. Remove only the 12 exact raw duplicates; retain remaining observations
  and group identical usable inputs in the approximately 80/20 train/test split
  and 5-fold CV (seed 42), preventing input-vector overlap between partitions.
- RBF SVM on about 33k training rows with CV may exceed 30 minutes. Limit its grid, use a linear SVM, or subsample and say so.

**Preprocessing ideas:** `unknown` as its own category vs imputed (config switch); the `pdays` flag; class weighting on/off.

**Swap: UCI Adult** — https://archive.ics.uci.edu/static/public/2/adult.zip. 48,842 rows, `?` in 3 categorical columns, official train/test files. Fewer missing values (2,399 of 32,561 training rows, 7%), so imputation choices will likely matter less.

## T2 Text — owner: Quang

**Confirmed: AG News**
- Links: https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet and https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet
- Verified in fresh Colab runtime (`t2/test_colab` at `b3d6ff9af8ee6de049fba25f7956dc9e7558109b`): `120,000` train (`sha256: fc508d6...`) and `7,600` test (`sha256: 71de87e...`) texts, 4 balanced classes (`0: World`, `1: Sports`, `2: Business`, `3: Sci/Tech`), columns `text` and `label`.
- Training texts (`120,000` raw survey): median `37` words, maximum `177`, `0` exact raw duplicates; cleaned `20,000`-row report subset: median `37` words, mean `37.28`, maximum `147`.

**Why**
- Short texts keep frozen MiniLM embedding extraction fast with `0.0%` truncation observed on the `1,024`-row preflight sample (`max=161` <= `256` tokens).
- Balanced classes and an official `7,600`-row test split make the TF-IDF vs. MiniLM comparison clean.
- Raw texts contain measurable noise (`#39;` in `29,696` rows, HTML entities in `5,243` rows, backslashes in `13,146` rows, wire tags `(Reuters)` in `12,801` and `(AP)` in `8,290`), motivating deterministic cleaning in `modules/text/cleaning.py`.

**Handled in `modules/text/` and `configs/text*.yaml`**
- Stratified `20,000`-row training subset (`5,000`/class, `seed=42`) and full `7,600`-row official test split in canonical ascending `row_index` order (`modules/text/data.py`).
- Deterministic cleaner (`modules/text/cleaning.py`) repairs malformed numeric entities, narrows HTML tag stripping (preserving `x<y and z>w` and `<MSFT.O>`), normalizes backslashes/possessives, and removes configurable wire tags (`strip_source_tags: true`) while preserving prose like `AP - a course` and `AP-based`.
- Compares TF-IDF (`[1, 1]`/`[1, 2]`, stopwords on/off inside sklearn `Pipeline`) and frozen `all-MiniLM-L6-v2` embeddings (`float32` `.npy` cached under `features/text/`) across 5-fold stratified CV (`seed=42`). Report details in `reports/t2_text.md`.

## T3 Image — owner: Minh

**Confirmed (KEEP): EuroSAT RGB**
- Link: `https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1` (`94.66 MB`, one folder per class)
- Full 27,000-image audit verified: **all 27,000 images are valid `64×64` `RGB`**, `0` corrupted files, `0` exact byte-level duplicates
- 10 classes with 2,000 to 3,000 images each (`1.5:1` max/min imbalance ratio; `Pasture` = 2,000; `Highway`, `Industrial`, `PermanentCrop`, `River` = 2,500; `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Residential`, `SeaLake` = 3,000)

**Why**
- Small download (`94.66 MB`) and compact `64×64` tiles run end-to-end well within Colab's 30-minute limit.
- Enough images and classes, with mild `1.5:1` class imbalance motivating Macro-F1 alongside Accuracy/Weighted-F1.
- Top-down Sentinel-2 satellite imagery exhibits genuine domain and spectral shift (`RGB` mean `[0.344, 0.380, 0.407]` vs. ImageNet `[0.485, 0.456, 0.406]`), unlike Oxford-IIIT Pet whose dog/cat breeds heavily overlap ImageNet-1K classes.

**Handle**
- No split in the zip: uses the shared stratified `80/20` split (`seed=42`: `21,600` train / `5,400` test).
- Direct Zenodo download avoids `madm.dfki.de` mirror timeouts (note: Zenodo blocks bare `User-Agent: Mozilla/5.0`, handled in `modules/image/data.py`).
- Extract features on a GPU runtime (or load cached `.npy` embeddings from GitHub Releases).

**Preprocessing ideas:** compare resize sizes (64, 128, 224); ImageNet normalisation; per-channel statistics in EDA.

**Swap: Oxford-IIIT Pet** — https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz. 37 breeds, about 7,400 images (unverified here). 792 MB and slow from the test machine. ImageNet already contains many dog and cat breeds, so results may be less informative.

## How to confirm or swap
1. Run the download in a fresh Colab runtime.
2. Reply on the pull request with **keep** or **swap to …** and one or two reasons.
3. If you pick something else, give the public link and show it meets the handout: T1 needs missing values and categorical columns; T2 several classes; T3 enough images and diversity.
4. Update your section here and the table in the README.
