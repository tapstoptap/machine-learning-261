# T2 Text Data Contract & Shared Loader Guide

## 1. Public Loader Interface (`modules/text`)

- `load_ag_news(cfg: dict | None = None, *, apply_cleaning: bool | None = None) -> dict`
  - **Input (`cfg`):** Dictionary loaded from `configs/text.yaml` (or a smoke/custom override). Reads `seed`, `data.{data_dir, train_size, test_size}`, and `cleaning.*`.
  - **Output (`dict`):**
    - `"train"`: `pd.DataFrame` with columns `["split", "row_index", "text", "label"]` (`row_index` is `int64` original zero-based Parquet row index; `label` is `int64`).
    - `"test"`: `pd.DataFrame` with the same schema.
    - `"label_names"`: `{0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}`.
    - `"metadata"`: includes `dataset`, `urls`, `files`, `sha256` (`{"train": ..., "test": ...}`), `seed`, `train_size`, `test_size`, `cleaning_enabled`, and `cleaning_params`.
- `to_xy(dataset: dict) -> tuple[list[str], list[str], np.ndarray, np.ndarray]`
  - Returns `(X_train, X_test, y_train, y_test)` in the exact ordered sequence of `dataset["train"]` and `dataset["test"]`.
- `clean_text(text: str, *, strip_source_tags: bool = True, ...) -> str` and `clean_records(df: pd.DataFrame, **clean_kwargs) -> pd.DataFrame`

Sample identity is `(split, row_index)`. Train sampling uses `np.random.default_rng(seed)` stratified by class without replacement and sorts selected `row_index` values ascending.

## 2. Adapter for `modules/common/runner.py`

When `modules/text/pipeline.py` is implemented in T2-03/T2-04, `load_data(cfg)` supplies `(X_train, X_test, y_train, y_test)` to `run_grid()` directly:

```python
from modules.text import load_ag_news, to_xy

def load_data(cfg: dict):
    dataset = load_ag_news(cfg)
    return to_xy(dataset)
```

## 3. Cache Validation (T2-04 MiniLM) & Identical CV Folds (T2-03 & T2-04)

- **Cache validation (T2-04):** Save `metadata["sha256"]`, `metadata["seed"]`, `metadata["train_size"]`, `metadata["test_size"]`, `metadata["cleaning_enabled"]`, `metadata["cleaning_params"]`, and the ordered `(split, row_index)` IDs (or their hash) alongside `features/text/*.npy` so cached embeddings are only reused when source Parquet files, sample order, and cleaning settings match.
- **Identical 5-fold CV:** Both T2-03 (TF-IDF) and T2-04 (MiniLM) must consume `dataset["train"]` in its returned ascending `row_index` order and pass `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (already the default in `modules/common/runner.py::run_grid()`).
