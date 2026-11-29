# Contribution log

Each member records their own work daily. Only list work that actually happened.

| Date | Member | Task | Hours | Evidence (commit, PR, file) |
|---|---|---|---|---|
| 2026-11-28 | Hoang Trong Huy Minh (`2452743`) | T3 EuroSAT RGB validation, Zenodo downloader, 27k-image EDA audit/figures, `ResNet-50` & `EfficientNet-B0` `.npy` pipeline, initial Colab notebook | 5.0 | Branch `t3/eurosat` commits `b65fcc5`, `d3feb7f`; `modules/image/{data,eda,features,pipeline}.py`, `configs/image.yaml`, `notebooks/task3_image.ipynb` |
| 2026-11-29 | Hoang Trong Huy Minh (`2452743`) | T3 Colab GPU/I/O optimization pass, `ViT-B/16` & vectorized `HOG` extractors, resize/scaler/`PCA`/`RBF-SVM` ablation suite, error analysis, and T3 report section | 4.5 | Commits `f4e3a97`, `17fbc51`, Phase 2 commit on `t3/eurosat`; `modules/image/experiments.py`, `configs/image_ablation.yaml`, `reports/results/image*.csv`, `reports/image_report.md` |
