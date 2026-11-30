# Contribution log

Each member records their own work daily. Only list work that actually happened.

| Date | Member | Task | Hours | Evidence (commit, PR, file) |
|---|---|---|---|---|
| 2026-11-28 | Khanh (AI-assisted implementation; owner review pending) | T1 configurable Bank Marketing pipeline, grouped split/CV, EDA, LR/SVM/RF + MLP, ablations, notebook, local validation and report section | Not recorded | `modules/tabular/`, `configs/tabular.yaml`, `notebooks/task1_tabular.ipynb`, `reports/tabular_report.md` |
| 2026-11-28 | Quang | T2-01..T2-04: AG News survey, shared loader/cleaner, TF-IDF & frozen MiniLM pipelines | TBD | `b3d6ff9`, `configs/text*.yaml`, `modules/text/{cleaning,data,tfidf,embeddings}.py`, `reports/t2_ag_news_survey.md`, `reports/t2_text_data_contract.md` |
| 2026-11-28 | Hoang Trong Huy Minh (`2452743`) | T3 EuroSAT RGB validation, Zenodo downloader, 27k-image EDA audit/figures, `ResNet-50` & `EfficientNet-B0` `.npy` pipeline, initial Colab notebook | 5.0 | Branch `t3/eurosat` commits `b65fcc5`, `d3feb7f`; `modules/image/{data,eda,features,pipeline}.py`, `configs/image.yaml`, `notebooks/task3_image.ipynb` |
| 2026-11-29 | Quang | T2-05: Integrated Colab notebook finalization and full report-profile Colab run (20k train / 7.6k test) | TBD | `notebooks/task2_text.ipynb`, `reports/results/text*.csv`, `reports/figures/text_*.png`, `features/text/ag_news_minilm_*` |
| 2026-11-29 | Hoang Trong Huy Minh (`2452743`) | T3 Colab GPU/I/O optimization pass, `ViT-B/16` & vectorized `HOG` extractors, resize/scaler/`PCA`/`RBF-SVM` ablation suite, error analysis, and T3 report section | 4.5 | Commits `f4e3a97`, `17fbc51`, Phase 2 commit on `t3/eurosat`; `modules/image/experiments.py`, `configs/image_ablation.yaml`, `reports/results/image*.csv`, `reports/image_report.md` |
| 2026-11-30 | Quang | T2-06: T2 report section, feature inventory, and handover documentation updates | TBD | `reports/t2_text.md`, `reports/datasets.md`, `features/LINKS.md`, `README.md` |
