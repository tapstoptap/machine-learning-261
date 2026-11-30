# Feature files

Files up to 50 MB live in this folder. Larger ones are uploaded as GitHub Release assets and listed here.

| Task | File | Shape | Size | Link |
|---|---|---|---|---|
| T2 Text | `ag_news_minilm_train.npy` (`float32`) | `(20000, 384)` | 29.30 MiB (30,720,128 B) | [text/ag_news_minilm_train.npy](text/ag_news_minilm_train.npy) |
| T2 Text | `ag_news_minilm_test.npy` (`float32`) | `(7600, 384)` | 11.13 MiB (11,673,728 B) | [text/ag_news_minilm_test.npy](text/ag_news_minilm_test.npy) |
| T2 Text | `ag_news_minilm_metadata.json` | — | 2,457 B | [text/ag_news_minilm_metadata.json](text/ag_news_minilm_metadata.json) |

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
