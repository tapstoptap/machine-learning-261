"""TF-IDF feature extraction and classification pipeline for AG News (T2-03)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from modules.text.data import load_ag_news, to_xy


def merge_text_config(
    data_cfg: dict[str, Any],
    tfidf_cfg: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Combine shared data/cleaning config with TF-IDF experiment config.

    When smoke=True, applies data_cfg["smoke"] overrides (400 train / 200 test)
    while keeping cleaning and TF-IDF settings intact.
    """
    merged = copy.deepcopy(data_cfg)
    smoke_overrides = merged.pop("smoke", None)
    if smoke and isinstance(smoke_overrides, dict):
        for key, value in smoke_overrides.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = copy.deepcopy(value)

    for key, value in tfidf_cfg.items():
        merged[key] = copy.deepcopy(value)
    return merged


def load_data(cfg: dict[str, Any] | None = None) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Load ordered AG News splits via the shared T2-02 loader.

    Returns (X_train, X_test, y_train, y_test) preserving the loader's
    train/test split, ascending row_index order, and int64 labels.
    """
    dataset = load_ag_news(cfg)
    return to_xy(dataset)


def _scalar_params(params: dict[str, Any]) -> dict[str, Any]:
    """Keep only non-list values when instantiating the base estimator."""
    return {k: v for k, v in params.items() if not isinstance(v, list)}


def build_pipeline(cfg: dict[str, Any]):
    """Build an unfitted sklearn Pipeline(tfidf -> model) from config.

    TfidfVectorizer lives inside the Pipeline so vocabulary and IDF weights are
    fitted strictly on each training fold during cross-validation.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    tfidf_cfg = cfg.get("tfidf") or {}
    ngram_raw = tfidf_cfg.get("ngram_range", (1, 1))
    ngram_range = (int(ngram_raw[0]), int(ngram_raw[1]))

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        stop_words=tfidf_cfg.get("stop_words", None),
        min_df=tfidf_cfg.get("min_df", 2),
        max_df=tfidf_cfg.get("max_df", 0.95),
        max_features=tfidf_cfg.get("max_features", None),
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
    )

    seed = int(cfg.get("seed", 42))
    model_cfg = cfg.get("model") or {}
    model_type = str(model_cfg.get("type", "lr")).lower()
    params = _scalar_params(model_cfg.get("params") or {})

    if model_type in {"lr", "logistic_regression"}:
        params.setdefault("max_iter", 1000)
        params.setdefault("random_state", seed)
        estimator = LogisticRegression(**params)
    elif model_type in {"svm", "linear_svc", "linear_svm"}:
        params.setdefault("random_state", seed)
        estimator = LinearSVC(**params)
    elif model_type in {"nb", "multinomial_nb"}:
        estimator = MultinomialNB(**params)
    else:
        raise ValueError(f"Unsupported TF-IDF model type: {model_type!r}")

    return Pipeline([("tfidf", vectorizer), ("model", estimator)])


def run_train_cv(
    cfg: dict[str, Any],
    X_train: list[str],
    y_train: np.ndarray,
    *,
    scoring: str = "f1_macro",
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run train-only StratifiedKFold GridSearchCV without touching the test set."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    seed = int(cfg.get("seed", 42))
    n_splits = int(cfg.get("cv", 5))
    params = (cfg.get("model") or {}).get("params") or {}
    param_grid = {
        f"model__{name}": value if isinstance(value, list) else [value]
        for name, value in params.items()
    }
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        build_pipeline(cfg),
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return {
        "best_score": float(search.best_score_),
        "best_params": dict(search.best_params_),
        "best_estimator": search.best_estimator_,
        "cv_results": search.cv_results_,
    }
