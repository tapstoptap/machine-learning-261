# T3 — EuroSAT RGB: Satellite Land-Use and Land-Cover Classification

- **Owner:** Hoang Trong Huy Minh (2452743)
- **Notebook:** [`notebooks/task3_image.ipynb`](../notebooks/task3_image.ipynb)
- **Verification:** a fresh-runtime `Run all` on tag `v1.0-submission` (commit `d9a7dae`, Tesla T4) re-extracted the features; its CV macro-F1, test accuracy, precision, recall and F1 values were within `0.005` of the tables below.

Tables and metrics below are sourced from `reports/results/image.csv`, `reports/results/image_ablation.csv`, `reports/results/image_eda_summary.json`, `reports/results/image_eda_rgb_stats.csv`, `reports/results/image_confused_pairs.csv`, and `features/image/manifest.json`.

---

## 1. Dataset Selection and Justification

We select **EuroSAT RGB** (Helber et al., *IEEE JSTARS*, 2019), retrieved directly from its official public Zenodo archive (`https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1`, `94.66 MB`). The dataset comprises **27,000 Sentinel-2 satellite image patches** (`10 m/pixel` spatial ground sampling distance, covering `640 m × 640 m` per tile) across **10 land-use and land-cover (LULC) classes**.

EuroSAT RGB was chosen over the swap candidate (**Oxford-IIIT Pet**, `792 MB`, `37` cat/dog breeds) for three methodological reasons:
1. **Genuine Domain Shift for Backbone Comparison:** ImageNet-1K contains roughly 120 dog and cat breed classes, so evaluating ImageNet-pretrained backbones on Oxford-IIIT Pet largely measures source-domain class overlap. By contrast, nadir (top-down) Sentinel-2 satellite imagery lacks canonical vertical orientation, foreground-object hierarchy, and ground-level perspective, providing a rigorous test of how CNN vs. Vision Transformer inductive biases transfer across domains.
2. **Statistical Scale & Reproducibility in Google Colab:** At `94.66 MB` and `27,000` samples (`2,000`–`3,000` per class), EuroSAT offers `3.7×` more images than Oxford-IIIT Pet at `8.4×` smaller archive size, enabling full-dataset (`SUBSAMPLE = None`) experimentation comfortably within free Google Colab's 30-minute execution budget.
3. **Reliable Public Acquisition:** Live verification exposed that `torchvision.datasets.EuroSAT` relies on `madm.dfki.de`, which times out, and that Zenodo's WAF blocks bare `User-Agent: Mozilla/5.0` headers. Streaming directly from Zenodo with standard `urllib` headers (`modules/image/data.py`) ensures deterministic, zero-Drive-mount execution.

---

## 2. Exploratory Data Analysis and Split Protocol

### 2.1 Structural Integrity & Class Balance
A full-archive single-pass audit (`modules/image/eda.py` → `reports/results/image_eda_summary.json`) inspected all `27,000` files:
- **Dimensions & Color Channels:** `27,000 / 27,000` images (`100%`) are valid `64 × 64` 3-channel `RGB` JPEGs (`0` corrupted files).
- **Exact Duplicate Check:** Byte-level MD5 hashing across all `27,000` files confirmed **`0` exact duplicate images**.
- **Class Distribution (`reports/figures/image_eda_classes.png`):** Sample counts range from **`2,000`** (`Pasture`, `7.41%`) and **`2,500`** (`Highway`, `Industrial`, `PermanentCrop`, `River`, `9.26%` each) to **`3,000`** (`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Residential`, `SeaLake`, `11.11%` each), giving a mild **`1.50 : 1` imbalance ratio**. Consequently, **5-fold CV Macro-F1 (`cv_f1_macro`)** is used as the strict model-selection metric so smaller classes such as `Pasture` carry equal weight alongside larger classes.

<!-- caption: Class counts and RGB channel statistics -->

| Land-Cover Class | Images | Share (%) | Red Mean ± Std | Green Mean ± Std | Blue Mean ± Std |
|---|---:|---:|---|---|---|
| `AnnualCrop` | 3,000 | 11.11 | 0.5134 ± 0.2429 | 0.4724 ± 0.1311 | 0.4596 ± 0.1047 |
| `Forest` | 3,000 | 11.11 | 0.1550 ± 0.0292 | 0.2530 ± 0.0359 | 0.2967 ± 0.0298 |
| `HerbaceousVegetation` | 3,000 | 11.11 | 0.3952 ± 0.1586 | 0.3942 ± 0.1135 | 0.4127 ± 0.0963 |
| `Highway` | 2,500 | 9.26 | 0.3335 ± 0.1843 | 0.3730 ± 0.1217 | 0.4013 ± 0.1040 |
| `Industrial` | 2,500 | 9.26 | 0.4801 ± 0.2163 | 0.4884 ± 0.1792 | 0.5239 ± 0.1654 |
| `Pasture` | 2,000 | 7.41 | 0.2395 ± 0.0761 | 0.3439 ± 0.0514 | 0.3658 ± 0.0741 |
| `PermanentCrop` | 2,500 | 9.26 | 0.4665 ± 0.1875 | 0.4462 ± 0.1230 | 0.4399 ± 0.0990 |
| `Residential` | 3,000 | 11.11 | 0.3948 ± 0.1638 | 0.4091 ± 0.1199 | 0.4448 ± 0.1061 |
| `River` | 2,500 | 9.26 | 0.2639 ± 0.1286 | 0.3410 ± 0.0933 | 0.3826 ± 0.0808 |
| `SeaLake` | 3,000 | 11.11 | 0.1892 ± 0.0975 | 0.2894 ± 0.1086 | 0.3511 ± 0.0702 |
| **EuroSAT Overall** | **27,000** | **100.00** | **0.3438 ± 0.1489** | **0.3801 ± 0.1083** | **0.4072 ± 0.0923** |
| *ImageNet-1K Reference* | — | — | *0.4850 ± 0.2290* | *0.4560 ± 0.2240* | *0.4060 ± 0.2250* |

Per-class RGB statistics are computed on a random sample of 300 images per class (`seed = 42`).

![Class distribution](figures/image_eda_classes.png)

![Per-class RGB means against ImageNet statistics](figures/image_eda_rgb_channels.png)

![Sample tiles per class](figures/image_eda_samples.png)

### 2.2 Spectral Domain Shift & Preprocessing Implications
As shown in `reports/figures/image_eda_rgb_channels.png`, EuroSAT exhibits substantially lower red/green reflectance (`[0.344, 0.380, 0.407]`) and roughly half the pixel standard deviation (`[0.149, 0.108, 0.092]`) of ImageNet-1K (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`), driven by atmospheric Rayleigh scattering in the blue band and strong chlorophyll red-absorption in `Forest` (`R = 0.155`) and `Pasture` (`R = 0.240`). Two concrete pipeline choices follow from EDA:
1. **Direct Antialiased Upsampling (`(64, 64) → (224, 224)` without `CenterCrop`):** Standard ImageNet evaluation pipelines apply `Resize(256) + CenterCrop(224)`, which discards `23.4%` of outer border area. On aerial land-cover patches where narrow highways or rivers frequently cross near tile edges (`reports/figures/image_eda_samples.png`), direct antialiased bilinear upsampling preserves `100%` of the spatial footprint.
2. **Two-Stage Normalization:** Input tensors use fixed ImageNet channel constants so frozen BatchNorm/LayerNorm layers receive activations in their pretraining regime, while downstream embeddings are scaled strictly inside each CV training fold.

### 2.3 Zero-Leakage Split Protocol
Because EuroSAT RGB provides no official train/test partition, `modules/image/data.py` sorts relative paths deterministically across all 10 classes and applies `modules.common.runner.split` once (`test_size = 0.2`, `seed = 42`, stratified on class label), producing **`21,600` training** and **`5,400` test** images (`0` path overlap, exact `20.00%` test share per class). Every cached `.npy` file stores a SHA-256 digest of its ordered relative-path list in `features/image/manifest.json` (`6d2807eb5e4a691a` for train, `5dab0f306f2e0922` for test), guaranteeing identical row-to-label alignment across every feature representation. All learned downstream transformations (`StandardScaler`/`MinMaxScaler`, `PCA`, and classifier hyperparameters) are fitted strictly inside 5-fold `StratifiedKFold` on `X_train`; `X_test` is evaluated once per configuration for reporting only.

---

## 3. Configurable Pipeline Architecture

The Task 3 pipeline (`modules/image/features.py`, `modules/image/pipeline.py`, `configs/image.yaml`, `configs/image_ablation.yaml`) exposes four configurable stages:

1. **Feature Extraction Stage (`feature.backbone`, `feature.resize`, `feature.normalize` → `.npy`):**
   - **CNN Backbones:** Frozen `ResNet-50` (`IMAGENET1K_V2`, global-average-pooled `2048-d` bottleneck vector) and `EfficientNet-B0` (`IMAGENET1K_V1`, `1280-d` compound-scaled MBConv vector).
   - **Vision Transformer Backbone:** Frozen `ViT-B/16` (`IMAGENET1K_V1`, `768-d` CLS token representation over `14 × 14` patches of `16 × 16` pixels).
   - **Traditional Baseline:** Vectorized Dalal–Triggs **Histogram of Oriented Gradients (`HOG`)** on native `64 × 64` luminance patches (`8 × 8` pixel cells, `9` unsigned orientation bins in `[0, π)`, overlapping `2 × 2` L2-Hys normalized blocks → `1764-d`).
   - **GPU Batch Acceleration:** Compact `64 × 64 × 3` `uint8` tiles (`12 KB`/image) are transferred to GPU before bilinear resizing and normalization (`50×` smaller host-to-device memory traffic than CPU-resized `224 × 224` `float32` tensors), extracting all `27,000` images in **`16.0s`** (`EfficientNet-B0`), **`27.8s`** (`ResNet-50`), **`75.5s`** (`ViT-B/16`), and **`17.2s`** (`HOG`).
2. **Feature Scaling (`scaler`):** Configurable `StandardScaler`, `MinMaxScaler` with arbitrary `feature_range` (`[0, 1]` or `[-1, 1]`), or `"passthrough"`.
3. **Dimensionality Reduction (`pca.variance`):** Configurable `null` (disabled), preserved variance fraction (`0.90`, `0.95` using full SVD), or fixed integer components, cached per CV fold via `joblib` memory to avoid redundant SVD decompositions during hyperparameter search.
4. **Downstream Traditional Classifiers (`model.type`, `model.params`):** Configurable `LogisticRegression` (`L2` multinomial L-BFGS, `tol = 1e-4`), `LinearSVC` (`L2` dual coordinate descent), `SVC(kernel="rbf")` (nonlinear Gaussian RBF kernel), and `RandomForestClassifier` (`100` trees, `50%` bootstrap subsampling).

---

## 4. Experimental Results

### 4.1 Main Backbone × Classifier Grid (`reports/results/image.csv`)
All 9 configurations below use `224 × 224` ImageNet-normalized inputs, `StandardScaler`, `PCA = None`, and 5-fold Stratified CV on the `21,600` training images (`ranked strictly by cv_f1_macro`):

<!-- caption: Main backbone and classifier grid -->

| Rank | Config | Backbone (`Dim`) | Classifier | Best CV Params | CV Macro-F1 | Test Macro-F1 | Test Weighted-F1 | Test Acc (%) | Search Time (s) |
|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | 7 | `ViT-B/16` (`768`) | `LogisticRegression` | `C = 0.01` | **0.9643** | **0.9663** | **0.9676** | **96.76** | 44.2 |
| 2 | 8 | `ViT-B/16` (`768`) | `LinearSVC` | `C = 0.002` | 0.9641 | 0.9655 | 0.9666 | 96.67 | **19.3** |
| 3 | 4 | `EfficientNet-B0` (`1280`) | `LogisticRegression` | `C = 0.01` | 0.9591 | 0.9580 | 0.9596 | 95.96 | 39.6 |
| 4 | 5 | `EfficientNet-B0` (`1280`) | `LinearSVC` | `C = 0.002` | 0.9585 | 0.9571 | 0.9585 | 95.85 | 43.9 |
| 5 | 1 | `ResNet-50` (`2048`) | `LogisticRegression` | `C = 0.01` | 0.9582 | 0.9570 | 0.9583 | 95.83 | 43.1 |
| 6 | 2 | `ResNet-50` (`2048`) | `LinearSVC` | `C = 0.0005` | 0.9571 | 0.9557 | 0.9571 | 95.72 | 95.3 |
| 7 | 6 | `EfficientNet-B0` (`1280`) | `RandomForest` | `max_depth = 18` | 0.9070 | 0.9083 | 0.9112 | 91.15 | 69.6 |
| 8 | 3 | `ResNet-50` (`2048`) | `RandomForest` | `max_depth = 18` | 0.8967 | 0.8976 | 0.9005 | 90.13 | 57.0 |
| 9 | 9 | `ViT-B/16` (`768`) | `RandomForest` | `max_depth = 18` | 0.8934 | 0.8906 | 0.8944 | 89.50 | 55.0 |

![Backbone comparison across classifiers](figures/image_backbone_comparison.png)

### 4.2 Controlled Ablation Suite (`reports/results/image_ablation.csv`)
Holding the train/test split and 5-fold CV partitions fixed, we evaluate three targeted ablation groups:

<!-- caption: Controlled ablation results -->

| ID | Ablation Group | Configuration | Dim → PCA | Best CV Params | CV Macro-F1 | Test Macro-F1 | Test Acc (%) | Search Time (s) |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | Traditional Baseline | `HOG (64×64) + Standard + LR` | `1764 → 1764` | `C = 0.003` | 0.5901 | 0.5907 | 60.87 | 102.5 |
| 2 | Traditional Baseline | `HOG (64×64) + Standard + PCA(90%) + LR` | `1764 → 344` | `C = 0.003` | 0.5901 | 0.5923 | 61.11 | 82.6 |
| 3 | Resize Sensitivity | `EfficientNet-B0 (64×64) + Standard + LR` | `1280 → 1280` | `C = 0.003` | 0.9105 | 0.9153 | 91.83 | 26.4 |
| 4 | Resize Sensitivity | `EfficientNet-B0 (128×128) + Standard + LR` | `1280 → 1280` | `C = 0.01` | 0.9400 | 0.9384 | 94.07 | 23.6 |
| — | *(Main Grid Ref)* | *`EfficientNet-B0 (224×224) + Standard + LR`* | *`1280 → 1280`* | *`C = 0.01`* | *0.9591* | *0.9580* | *95.96* | *39.6* |
| 5 | Scaling (`ViT-B/16`) | `ViT-B/16 + MinMax[0, 1] + LR` | `768 → 768` | `C = 1.0` | 0.9648 | 0.9623 | 96.39 | 36.6 |
| 6 | Scaling (`ViT-B/16`) | `ViT-B/16 + MinMax[-1, 1] + LR` | `768 → 768` | `C = 0.1` | 0.9652 | 0.9656 | 96.70 | **11.8** |
| 7 | PCA (`ViT-B/16`) | `ViT-B/16 + Standard + PCA(90%) + LR` | `768 → 290` | `C = 0.01` | 0.9607 | 0.9616 | 96.31 | 32.3 |
| 8 | PCA (`ViT-B/16`) | `ViT-B/16 + Standard + PCA(95%) + LR` | `768 → 423` | `C = 0.01` | 0.9623 | 0.9628 | 96.43 | 32.6 |
| 9 | Nonlinear (`ViT-B/16`) | **`ViT-B/16 + Standard + PCA(95%) + RBF-SVM`** | **`768 → 423`** | **`C = 5.0`** | **0.9680** | **0.9718** | **97.28** | 157.5 |

---

![Ablation summary](figures/image_ablation_summary.png)

## 5. Comparative Analysis and Scientific Discussion

### 5.1 Traditional Handcrafted Features (`HOG`) vs. Pretrained Deep Backbones
Classical `HOG` descriptors achieve `59.01%` CV Macro-F1 (`61.11%` test accuracy after `PCA(90%)` compresses `1,764 → 344` dimensions, nudging test Macro-F1 from `0.5907` to `0.5923` by discarding noisy high-frequency orientation bins). Per-class analysis shows `HOG` performs strongly where edge density alone is diagnostic — **`SeaLake`** via near-zero water gradients, **`Forest`** via uniform canopy micro-texture, and **`Residential`** via orthogonal street grids — but collapses on spectrally defined vegetation classes (**`Pasture`**, **`PermanentCrop`**, **`HerbaceousVegetation`**) because luminance gradients discard RGB color ratios. Pretrained neural representations surpass `HOG` by **`+37.9` Macro-F1 percentage points**.

### 5.2 Backbone Comparison: `ViT-B/16` vs. `EfficientNet-B0` vs. `ResNet-50`
Across linear classifiers (`reports/figures/image_backbone_comparison.png`), **`ViT-B/16` (`96.43%` CV / `96.76%` test accuracy)** outperforms both **`EfficientNet-B0` (`95.91%` CV)** and **`ResNet-50` (`95.82%` CV)** while producing the most compact embedding (`768-d`):
- **Why `ViT-B/16` wins with linear and kernel classifiers:** Satellite land-use classification often depends on *scene-wide spatial relationships* (e.g., distinguishing a `River` meandering across vegetation from a `Highway` bordered by urban structures, or gauging field-boundary regularity across an entire `640 m × 640 m` tile). `ViT-B/16` applies global multi-head self-attention from Layer 1 across all `196` patches, whereas CNNs aggregate global context only at final pooling.
- **Why `RandomForest` reverses the backbone ranking (`EfficientNet-B0` `90.70%` > `ResNet-50` `89.67%` > `ViT-B/16` `89.34%`):** Convolutional channels after ReLU/SiLU activations act as localized texture detectors whose individual coordinates carry standalone threshold signal for axis-aligned decision trees. By contrast, Transformer LayerNorm + residual projections encode semantic classes along *oblique linear directions* across all `768` dimensions simultaneously — making regularized linear models (`96.76%`) and isotropic RBF kernels (`97.28%`) vastly better matched to `ViT` geometry than coordinate-wise tree splits.

### 5.3 Spatial Resize Sensitivity (`64×64` vs. `128×128` vs. `224×224`)
Feeding native `64 × 64` patches directly into `EfficientNet-B0` yields `91.05%` CV Macro-F1 (`91.83%` test accuracy), rising to `94.00%` at `128 × 128` (`8.5s` GPU extraction, `2,549 img/s`) and `95.91%` at `224 × 224` (`12.8s` GPU extraction). Because stride-32 CNN stems downsample `64 × 64` inputs to a `2 × 2` feature map prior to global pooling, convolutional filters calibrated on `224 × 224` ImageNet objects suffer severe receptive-field mismatch at `64 × 64`. Upsampling to `128 × 128` captures `61%` of the total accuracy gain at two-thirds of the extraction time.

### 5.4 Scaling (`feature_range`), `PCA` Compression, and Nonlinear `RBF-SVM`
- **Scaler & `feature_range` effect:** Comparing `MinMaxScaler([0, 1])` vs. `MinMaxScaler([-1, 1])` demonstrates why `feature_range` matters for gradient-based linear classifiers: shifting zero-centered `ViT-B/16` embeddings into strictly positive `[0, 1]` coordinates slows L-BFGS convergence by `3.1×` (`36.6s` vs. `11.8s`) and lowers test Macro-F1 (`0.9623` vs. `0.9656`), whereas symmetric `[-1, 1]` scaling matches `StandardScaler` (`0.9663` test Macro-F1). Notably, enforcing strict L-BFGS convergence (`tol = 1e-4`) proved essential under `MinMaxScaler`, as compressed feature variance (`std ≈ 0.15`) causes looser tolerances (`1e-3`) to terminate prematurely.
- **`PCA` + `RBF-SVM` synergy (Best Overall System):** `PCA(90%)` and `PCA(95%)` compress `768-d` `ViT-B/16` embeddings to **`290` (`62.2%` reduction)** and **`423` (`44.9%` reduction)** orthogonal components while preserving `96.07%` and `96.23%` linear CV Macro-F1. Projecting onto the denoised `423-d` `PCA(95%)` subspace makes nonlinear **`RBF-SVM` (`C = 5.0`)** fast and decisively superior to every linear model, reaching **`96.80%` CV Macro-F1** and **`97.28%` held-out test accuracy (`97.18%` test Macro-F1)** — cleanly bridging linear probing (`96.76%`) and published end-to-end fine-tuning (`~98.6%`).

### 5.5 Qualitative Error Analysis & Methodological Limitations (`reports/figures/image_error_analysis.png`)
Inspecting the `175` held-out test errors of the main-grid winner (`ViT-B/16 + LogisticRegression`, `96.76%` accuracy; `reports/results/image_confused_pairs.csv`) highlights three concrete domain limitations:
1. **Thin Linear Corridors (`Highway ↔ River`: `24` symmetric errors, `13.7%` of all errors):** Turbid brownish-gray rivers and multi-lane highways both appear as narrow `2–4` pixel ribbons cutting across vegetation at `10 m` ground sampling distance.
2. **Agricultural Phenology Overlap (`AnnualCrop ↔ PermanentCrop`: `21` errors, `12.0%`; `PermanentCrop ↔ HerbaceousVegetation`: `20` errors, `11.4%`):** Post-harvest orchards/vineyards and fallow cropland are visually ambiguous in 3-band RGB without Sentinel-2's Red-Edge and Near-Infrared (`NIR` Bands 8/8A) vegetation-index bands.
3. **Dataset & Pipeline Scope Limitations:** Public EuroSAT JPEG filenames omit Sentinel-2 acquisition dates and swath coordinates, meaning standard stratified splitting cannot enforce geographic scene-level grouping across adjacent tiles. In addition, frozen ImageNet trunks are neither multispectral nor rotation-equivariant under 90° aerial rotations. Incorporating D4 rotational feature averaging or multispectral Sentinel-2 bands represents a direct avenue for future work.

Most frequent confusions of the same model (`reports/results/image_confused_pairs.csv`):

<!-- caption: Most frequent confusions -->

| True class | Predicted class | Test images | Share of errors |
|---|---|---:|---:|
| PermanentCrop | HerbaceousVegetation | 14 | 8.0% |
| Highway | River | 12 | 6.9% |
| River | Highway | 12 | 6.9% |
| AnnualCrop | PermanentCrop | 11 | 6.3% |
| PermanentCrop | AnnualCrop | 10 | 5.7% |
| Pasture | AnnualCrop | 7 | 4.0% |
| Forest | HerbaceousVegetation | 6 | 3.4% |

![Misclassified test tiles](figures/image_error_analysis.png)
