# 5. Reproducibility and limitations

- **Verification run:** all three notebooks were run in fresh Colab runtimes on tag `v1.0-submission` (commit `d9a7dae`) and finished without errors. Their outputs are saved in `notebooks/`. Later commits change documentation and saved notebook outputs; the code in `modules/` and `configs/` is the same.
- **Agreement with the tables:** T1 and T2 reproduced their reported metrics. T3 re-extracted its features on a GPU and its main metrics were within 0.005.
- **How to run:** open a Colab link from the front page and choose **Runtime → Run all**. T1 and T2 run on CPU; use a T4 GPU for T3. No cloud drive is mounted.
- **Features:** T1 and T2 feature files are in `features/`. T3 files are large and are published as [release assets](https://github.com/tapstoptap/machine-learning-261/releases/tag/t3-features-v1), listed in `features/LINKS.md`.
- **Limitations:** results use one seed and one split per task, without significance tests. T1 uses a random split although the data is chronological. T2 uses a 20,000-row training subset, and its cross-validation folds contain some duplicate cleaned texts. T3 cannot group neighbouring satellite tiles by scene.

# 6. Task distribution and contribution

<!-- caption: Task distribution and contribution -->

| Member | Student ID | Tasks | Evidence | Contribution |
|---|---|---|---|---|
| Nguyen Minh Phuc | 2453005 | Team leader: workflow plan, repository skeleton and shared modules, notebook template, dataset suggestions, merging the task branches, Colab verification runs of all three notebooks, README and combined report | Pull request #1; merges of #1–#4; commit `80935fc` | 100% |
| Nguyễn Cáp Quốc Khánh | 2452500 | T1: configurable tabular pipeline, EDA, model grid, MLP comparison, ablations, notebook, report section | Pull request #2 | 100% |
| Nguyễn Minh Quang | 2453052 | T2: dataset survey and data contract, loader and cleaning, TF-IDF and MiniLM pipelines, notebook, report section, error and overlap analysis, README reproduction guide | Pull requests #3 and #6 | 100% |
| Hoang Trong Huy Minh | 2452743 | T3: image EDA, feature extraction, model grid, ablations, error analysis, notebook, report section | Pull request #4 | 100% |

# References

1. S. Moro, P. Cortez and P. Rita, "A data-driven approach to predict the success of bank telemarketing", *Decision Support Systems*, 2014. doi:10.1016/j.dss.2014.03.001.
2. X. Zhang, J. Zhao and Y. LeCun, "Character-level convolutional networks for text classification", *NeurIPS*, 2015 (AG News).
3. P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: a novel dataset and deep learning benchmark for land use and land cover classification", *IEEE JSTARS*, 2019.
