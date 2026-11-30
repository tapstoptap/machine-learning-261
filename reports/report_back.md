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

## Collaboration

The team shared work through one public [GitHub repository](https://github.com/tapstoptap/machine-learning-261) from 28 to 30 November 2026. The shared code and each task were developed on separate branches and brought into `main` through pull requests, which the team leader merged. Merging the task branches produced conflicts only in shared files (the README, dataset notes, contribution log and feature list), resolved by keeping every task's content. Each member's work is recorded in `reports/contribution_log.md`.

<!-- caption: Branches, pull requests and commits by member -->

| Member | GitHub account | Branch | Pull requests | Commits (merge commits excluded) |
|---|---|---|---|---|
| Nguyen Minh Phuc | tapstoptap | `common/skeleton`, `main` | [#1](https://github.com/tapstoptap/machine-learning-261/pull/1); opened [#4](https://github.com/tapstoptap/machine-learning-261/pull/4) | `284c393`, `196304b`, `cd4d766`, `3706594`, `bc5e46c` (28 Nov); integration and report commits (30 Nov) |
| Nguyễn Cáp Quốc Khánh | KhanhQuoc2926 | `t1/bank-marketing` | [#2](https://github.com/tapstoptap/machine-learning-261/pull/2) | 5 commits, `caa9357` to `ba377dc` (28 Nov) |
| Nguyễn Minh Quang | quangnguyencomeng | `t2/ag` | [#3](https://github.com/tapstoptap/machine-learning-261/pull/3), [#6](https://github.com/tapstoptap/machine-learning-261/pull/6) | `b3d6ff9` (28 Nov), `d037dec`, `0ab7cb4` (30 Nov) |
| Hoang Trong Huy Minh | HminhHminh | `t3/eurosat` | [#4](https://github.com/tapstoptap/machine-learning-261/pull/4) | 10 commits, `b65fcc5` to `b7101e4` (28 and 29 Nov) |

# References

1. S. Moro, P. Cortez and P. Rita, "A data-driven approach to predict the success of bank telemarketing", *Decision Support Systems*, 2014. doi:10.1016/j.dss.2014.03.001.
2. X. Zhang, J. Zhao and Y. LeCun, "Character-level convolutional networks for text classification", *NeurIPS*, 2015 (AG News).
3. P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: a novel dataset and deep learning benchmark for land use and land cover classification", *IEEE JSTARS*, 2019.
