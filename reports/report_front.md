# Machine Learning Course Assignment

**CO3117 · Semester I, Academic Year 2026–2027**

Ho Chi Minh City University of Technology, VNU-HCM, Faculty of Computer Science and Engineering

**Instructor:** Dr. Truong Vinh Lan

<!-- caption: Group members and tasks -->

| Full name | Student ID | Email | Task |
|---|---|---|---|
| Nguyen Minh Phuc | 2453005 | phuc.nguyen2453005@hcmut.edu.vn | Team leader |
| Nguyễn Cáp Quốc Khánh | 2452500 | khanh.nguyen2962452500@hcmut.edu.vn | T1 Tabular |
| Nguyễn Minh Quang | 2453052 | quang.nguyencomeng24@hcmut.edu.vn | T2 Text |
| Hoang Trong Huy Minh | 2452743 | minh.hoangtrong1101@hcmut.edu.vn | T3 Image |

**GitHub repository:** <https://github.com/tapstoptap/machine-learning-261>

<!-- caption: Colab notebooks -->

| Task | Colab notebook |
|---|---|
| T1 Tabular | [task1_tabular.ipynb](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task1_tabular.ipynb) |
| T2 Text | [task2_text.ipynb](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task2_text.ipynb) |
| T3 Image | [task3_image.ipynb](https://colab.research.google.com/github/tapstoptap/machine-learning-261/blob/v1.0-submission/notebooks/task3_image.ipynb) |

# 1. Introduction

The goal is to build configurable machine learning pipelines for tabular, text and image data, covering exploratory data analysis (EDA), preprocessing, feature extraction, training and evaluation, then to compare configurations and explain the results. The tabular task also compares a deep learning model, a multilayer perceptron (MLP), against the traditional pipeline.

## 1.1 Datasets

<!-- caption: Datasets used -->

| Task | Dataset | Samples | Classes | Train / test used | Why chosen |
|---|---|---|---|---|---|
| T1 | UCI Bank Marketing | 41,188 rows | 2 (11.27% positive) | 32,953 / 8,223 | Categorical columns, values missing as `unknown`, class imbalance |
| T2 | AG News | 120,000 train, 7,600 test | 4, balanced | 20,000 / 7,600 | Several topics, official test split, noisy raw text |
| T3 | EuroSAT RGB | 27,000 images | 10 | 21,600 / 5,400 | Satellite images differ from the ImageNet pretraining domain |

## 1.2 Shared pipeline design

All tasks share the same stages and conventions:

- **Configuration:** YAML files in `configs/` switch preprocessing, features, models and hyperparameter grids without code changes.
- **Shared modules:** `modules/common/` provides config expansion, downloading, metrics, plots and a grid runner. Task code lives in `modules/tabular/`, `modules/text/` and `modules/image/`.
- **Model selection:** hyperparameters are chosen by cross-validated macro F1 on training data only (5 folds, seed 42). Test scores are reported and never used for selection.
- **Leakage control:** fitted preprocessing steps (imputation, encoding, scaling, PCA, TF-IDF) are inside scikit-learn pipelines. Frozen pretrained encoders extract features without being trained on our data.
- **Task adaptations:** T1 groups identical input rows in its split and folds. T2 selects the best configuration per representation and classifier before testing. T3 uses a stratified split.
- **Evaluation:** accuracy, precision, recall and F1 (macro and weighted), run times and confusion matrices. Result tables come from the CSV files in `reports/results/`.

## 1.3 Summary of results

<!-- SUMMARY -->

Scores are comparable within a task only, since datasets, class counts and class balance differ.

- **Tabular:** the class-weighted random forest has higher macro F1 than the MLP, while the MLP has higher accuracy. The MLP has no class weighting, so this is not a fully matched comparison.
- **Text:** TF-IDF is slightly ahead of frozen MiniLM embeddings with both logistic regression and linear SVM.
- **Image:** pretrained deep features are far ahead of the handcrafted HOG descriptor.

Across the tasks, a learned representation did not automatically win. It gave a large gain for images, where HOG discards colour. It gave no gain for news topics, where individual words already separate the classes well, and the MLP did not improve macro F1 on the tabular data. These are observations from this setup; we did not test their causes.
