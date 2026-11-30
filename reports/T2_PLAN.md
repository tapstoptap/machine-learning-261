# T2 Text Implementation Plan — AG News

- **Owner** — Quang
- **Local branch** — `quang_T2`, based on `common/skeleton` at `cd4d766`
- **Scope** — Deliver all of T2 using the existing skeleton, from dataset selection through the notebook, experiments, feature files, and report section.
- **Language** — Use English for all project documentation, code (including identifiers and docstrings), code comments, notebook markdown, and report text. Use Vietnamese in chat.
- **Working location** — Keep all changes and project outputs inside this repository on `quang_T2`. Push only after Quang explicitly approves.

Section 4.2 of the assignment requires a traditional text representation, a modern embedding, and a performance comparison. The embedding must be saved and reloaded for training. The planned comparison uses **TF-IDF and pretrained MiniLM on AG News**. Fine-tuning, BoW, and Word2Vec/GloVe are extensions.

## Step 1 — Confirm the dataset and fix the splits

- [ ] Include the two public AG News Parquet URLs in the notebook. Download the files with `modules/common/download.py` and read them with `pandas.read_parquet`. Check the columns, label type, row counts, four classes, and empty values.
- [ ] Verify both downloads on a fresh Colab runtime. Update the T2 section of `reports/datasets.md` and the dataset status in the README once confirmed. Store downloaded data under `data/` in the repository.
- [ ] Preserve the official train/test split. Use small stratified samples from both splits for smoke tests. For the report, sample approximately 20,000 training examples with seed 42 and keep all 7,600 official test examples. Adjust the training sample size only if Colab runtime makes it necessary, and document the change.
- [ ] Fix sample order, IDs, and labels within each split. Use the same samples and training folds for both representations.

**Done when** Colab downloads both files automatically, class counts are verified, and repeating the run with the same seed produces the same sample IDs.

## Step 2 — Explore the data and decide how to clean it

- [ ] On the training split, summarize class counts, words per document, text length distribution, and word frequencies. Check for empty and duplicate texts. Label statistics clearly as coming from either the original training set or the experiment subset.
- [ ] Count and inspect malformed HTML entities, backslashes, and source tags such as `(Reuters)` and `(AP)`. Retain before-and-after examples that explain each cleaning decision.
- [ ] Save EDA figures under `reports/figures/`. Use training data to decide which preprocessing options and variants to test.

**Done when** the EDA includes tables, figures, and evidence for each cleaning step in the pipeline.

## Step 3 — Configure and implement the TF-IDF baseline

- [ ] Create `configs/text.yaml` for the seed, fold count, sample size, cleaning options, stopword handling, n-grams, encoder, and classifier. Start with a small grid to measure runtime.
- [ ] Implement `modules/text/pipeline.py` using the skeleton interface. Return `X_train, X_test, y_train, y_test` from `load_data(cfg)`. Return an unfitted scikit-learn pipeline from `build_pipeline(cfg)`, with the classifier step named `model`. Move data loading or cleaning into a separate T2 module if it becomes substantial.
- [ ] Put TF-IDF inside the scikit-learn pipeline so vocabulary and IDF are fitted on the training portion of each fold. Start with Logistic Regression, then add Multinomial Naive Bayes and Linear SVM. Compare unigrams with unigrams plus bigrams.
- [ ] Run a smoke test covering the loader, pipeline, metrics table, and confusion matrix.

**Done when** the YAML configuration drives a reproducible run from raw text to evaluation outputs.

## Step 4 — Extract, save, and reload MiniLM embeddings

- [ ] Use `all-MiniLM-L6-v2` as a frozen pretrained encoder. Configure the model, batch size, and tokenizer length limit. Install additional dependencies from the notebook.
- [ ] Implement feature extraction using the workflow's `extract_features(cfg, X)` interface. Encode in batches and save separate `float32` train and test arrays under `features/text/` using the shared helper. Record the dataset, split, sample IDs, encoder, and preprocessing settings that affect the embeddings.
- [ ] Reload the saved `.npy` files before classifier training. Verify row counts and ID/label alignment. Train Logistic Regression and Linear SVM on the embeddings. Run Multinomial Naive Bayes on TF-IDF features.
- [ ] Reuse the saved embeddings across classifiers. Regenerate them when the sample set, encoder, or relevant cleaning settings change. Measure embedding extraction time separately.

**Done when** both classifiers can train from the saved embedding files and each prediction aligns with the correct label.

## Step 5 — Run experiments and save results

- [ ] Compare **TF-IDF + Logistic Regression** and **MiniLM + Logistic Regression** on the same samples and folds. Add Linear SVM for both representations and Naive Bayes for TF-IDF.
- [ ] Choose configurations by macro-F1 in training cross-validation, using five folds by default. Evaluate the selected reporting configurations on the official test set. The current `run_grid()` evaluates every supplied configuration on test, so use it for the reporting configurations after selection on training CV. Reuse the existing metrics and plotting helpers.
- [ ] Use distinct output names for separate `run_grid()` calls to retain each run's results. Combine the rows in `reports/results/text.csv`. Record the representation, classifier, parameters, sample counts, CV score, test metrics, and timing. Save a confusion matrix for each reporting configuration.
- [ ] If time permits, test one preprocessing choice motivated by EDA, such as retaining or removing source tags. Keep the data and folds fixed for the comparison.

**Done when** the CSV and figures support comparisons across representations, classifiers, and runtime costs.

## Step 6 — Finish the notebook and verify it in Colab

- [ ] Create `notebooks/task2_text.ipynb`. Run dependency installation, module imports, data download, EDA, TF-IDF, embedding extraction and reload, evaluation, and result export in order.
- [ ] Keep the notebook, modules, and configuration in the repository. While the branch is local, use copies of the required files if needed for an authorized Colab test and document the setup. The submission notebook should retrieve the version of the source selected by the group and download the dataset directly from its public URLs. Verify this setup once Quang approves the push and the source becomes accessible.
- [ ] Run the smoke profile first. Then use `Run all` with the report profile on a fresh Colab runtime. Verify that the notebook runs without mounting a personal Drive, produces the expected files, and meets the group's 30-minute target.

**Done when** a fresh runtime executes the entire notebook and generates the embeddings, CSV, and figures from scratch.

## Step 7 — Write and hand over the T2 report section

- [ ] Write `reports/t2_text.md` for the group's PDF report. Cover the dataset choice, EDA, splits, text cleaning, both representations, CV settings, results, error analysis, and limitations.
- [ ] Source all numbers from the generated outputs. Document the training sample size, why it was sampled, encoder and classifier runtimes, commonly confused classes, and the conditions of each comparison.
- [ ] Update the T2 entries in the README, `reports/datasets.md`, `reports/contribution_log.md`, and `features/LINKS.md` to reflect actual progress. Attach the features or list verified download links once available.
- [ ] Verify the handover includes the notebook, T2 modules, YAML configuration, results CSV, EDA figures, confusion matrices, train/test embedding files and metadata or verified download links, and the report section.

## Milestones

- **First working run** — Complete Steps 1–4 on small samples, with Logistic Regression working on both representations and the MiniLM branch reading its saved `.npy` files.
- **T2 complete** — Run the report profile, finish the main experiments, verify the clean Colab run, and prepare the Step 7 handover.
- **Extensions** — Add BoW, Word2Vec/GloVe, or more preprocessing variants if the group needs additional comparisons.

