# Datasets (draft, 28 Nov 2026)

Each owner **keeps or swaps** their draft by **Sat 28 Nov, 15:00** (GMT+7).

The instructor leaves the choice to the team, and using the same dataset as another team is fine. The **preprocessing must be solid and must not duplicate another team's**, so treat the ideas below as a starting point and justify your own decisions.

Figures below were checked on the downloaded files, except where marked "unverified". T1 now has a user-supplied Colab experiment archive; download checks for other tasks remain as originally recorded.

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

**Draft: AG News**
- Links: https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet and https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet
- 120,000 train and 7,600 test texts, 4 balanced classes, columns `text` and `label`
- Training texts: median 37 words, maximum 177, no exact duplicates

**Why**
- Short texts keep embedding extraction fast.
- Balanced classes and an official test split make the traditional vs embedding comparison clean.
- The raw text is visibly noisy, which gives preprocessing real work.

**Handle**
- Subsample the training set (about 20k, stratified) and keep the official test set.
- Artifacts among the 120,000 training texts: `#39;` in 29,696, leftover HTML entities in 5,294, backslashes in 13,146.
- Source tags `(Reuters)` (12,801) and `(AP)` (8,290) may hint at the class.

**Preprocessing ideas:** repair entities and backslashes; remove source tags (config switch); stopword and n-gram options.

**Swap: 20 Newsgroups** — `sklearn.datasets.fetch_20newsgroups` (download file: https://ndownloader.figshare.com/files/5975967). 20 classes and longer documents (unverified here). Harder and richer, but remove headers, footers and quotes to avoid leakage, and expect to handle token limits for embeddings.

## T3 Image — owner: Minh

**Draft: EuroSAT RGB**
- Link: https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip (95 MB, one folder per class)
- 27,000 images, 10 classes with 2,000 to 3,000 each; a 1-in-20 sample is all 64×64 RGB

**Why**
- Small download and small images suit Colab.
- Enough images and classes, with mild imbalance to report in EDA.
- Satellite imagery differs from the natural photos the ImageNet backbones were trained on, so the backbone comparison has something to explain.

**Handle**
- No split in the zip: use the shared stratified split, seed 42.
- Extract features on a GPU runtime. On CPU, subsample.
- Zenodo took a few minutes from the test machine; check the speed in Colab.

**Preprocessing ideas:** compare resize sizes (64, 128, 224); ImageNet normalisation; per-channel statistics in EDA.

**Swap: Oxford-IIIT Pet** — https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz. 37 breeds, about 7,400 images (unverified here). 792 MB and slow from the test machine. ImageNet already contains many dog and cat breeds, so results may be less informative.

## How to confirm or swap
1. Run the download in a fresh Colab runtime.
2. Reply on the pull request with **keep** or **swap to …** and one or two reasons.
3. If you pick something else, give the public link and show it meets the handout: T1 needs missing values and categorical columns; T2 several classes; T3 enough images and diversity.
4. Update your section here and the table in the README.
