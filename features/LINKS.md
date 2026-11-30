# Feature files

Files up to 50 MB live in this folder (or are excluded when task directories hold full-dataset embedding suites). Larger `.npy` files (`> 50 MB`) are uploaded as GitHub Release assets and listed here alongside provenance in `features/<task>/manifest.json`.

Task 3 Release Page: https://github.com/tapstoptap/machine-learning-261/releases/tag/t3-features-v1

| Task | File | Shape | Size | Link |
|---|---|---|---|---|
| T2 Text | `ag_news_minilm_train.npy` (`float32`) | `(20000, 384)` | 29.30 MiB (30,720,128 B) | [text/ag_news_minilm_train.npy](text/ag_news_minilm_train.npy) |
| T2 Text | `ag_news_minilm_test.npy` (`float32`) | `(7600, 384)` | 11.13 MiB (11,673,728 B) | [text/ag_news_minilm_test.npy](text/ag_news_minilm_test.npy) |
| T2 Text | `ag_news_minilm_metadata.json` | — | 2,457 B | [text/ag_news_minilm_metadata.json](text/ag_news_minilm_metadata.json) |
| T3 Image | `features/image/resnet50_r224_imagenet_train.npy` | `(21600, 2048)` | `176.95 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/resnet50_r224_imagenet_train.npy) |
| T3 Image | `features/image/resnet50_r224_imagenet_test.npy` | `(5400, 2048)` | `44.24 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/resnet50_r224_imagenet_test.npy) |
| T3 Image | `features/image/efficientnet_b0_r224_imagenet_train.npy` | `(21600, 1280)` | `110.59 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/efficientnet_b0_r224_imagenet_train.npy) |
| T3 Image | `features/image/efficientnet_b0_r224_imagenet_test.npy` | `(5400, 1280)` | `27.65 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/efficientnet_b0_r224_imagenet_test.npy) |
| T3 Image | `features/image/vit_b_16_r224_imagenet_train.npy` | `(21600, 768)` | `66.36 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/vit_b_16_r224_imagenet_train.npy) |
| T3 Image | `features/image/vit_b_16_r224_imagenet_test.npy` | `(5400, 768)` | `16.59 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/vit_b_16_r224_imagenet_test.npy) |
| T3 Image | `features/image/hog_r64_none_train.npy` | `(21600, 1764)` | `152.41 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/hog_r64_none_train.npy) |
| T3 Image | `features/image/hog_r64_none_test.npy` | `(5400, 1764)` | `38.10 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/hog_r64_none_test.npy) |
| T3 Image | `features/image/efficientnet_b0_r128_imagenet_train.npy` | `(21600, 1280)` | `110.59 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/efficientnet_b0_r128_imagenet_train.npy) |
| T3 Image | `features/image/efficientnet_b0_r128_imagenet_test.npy` | `(5400, 1280)` | `27.65 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/efficientnet_b0_r128_imagenet_test.npy) |
| T3 Image | `features/image/efficientnet_b0_r64_imagenet_train.npy` | `(21600, 1280)` | `110.59 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/efficientnet_b0_r64_imagenet_train.npy) |
| T3 Image | `features/image/efficientnet_b0_r64_imagenet_test.npy` | `(5400, 1280)` | `27.65 MB` | [Download `.npy`](https://github.com/tapstoptap/machine-learning-261/releases/download/t3-features-v1/efficientnet_b0_r64_imagenet_test.npy) |

## T1 tabular (Google Colab full-data run)

| Task | File | Shape | Size MB | Link |
| --- | --- | --- | --- | --- |
| T1 | X_train.npy | [32953, 57] | 7.513 | [download](tabular/X_train.npy) |
| T1 | y_train.npy | [32953] | 0.264 | [download](tabular/y_train.npy) |
| T1 | row_ids_train.npy | [32953] | 0.264 | [download](tabular/row_ids_train.npy) |
| T1 | X_test.npy | [8223, 57] | 1.875 | [download](tabular/X_test.npy) |
| T1 | y_test.npy | [8223] | 0.066 | [download](tabular/y_test.npy) |
| T1 | row_ids_test.npy | [8223] | 0.066 | [download](tabular/row_ids_test.npy) |

[Manifest](tabular/manifest.json). Fitted on train only; 57 features.
Recorded environment: scikit-learn 1.6.1; seed 42.
