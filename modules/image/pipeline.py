"""Task 3 (Image) shared pipeline contract: load_data, extract_features, build_pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC

from modules.common.features import save_features
from modules.image.features import ensure_split_features, extract_backbone_arrays


def extract_features(cfg: dict, X) -> np.ndarray:
    """Extract float32 backbone embeddings for image paths X and optionally save as .npy."""
    if isinstance(X, pd.DataFrame):
        paths = X["path"].tolist()
    elif isinstance(X, pd.Series):
        paths = X.tolist()
    else:
        paths = [str(p) for p in X]

    embeddings, _ = extract_backbone_arrays(paths, cfg)
    feature_name = cfg.get("feature_name")
    if feature_name:
        save_features("image", feature_name, embeddings)
    return embeddings


def load_data(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return pre-extracted (or freshly extracted) X_train, X_test, y_train, y_test."""
    X_train, X_test, y_train, y_test = ensure_split_features(cfg)
    if not (np.isfinite(X_train).all() and np.isfinite(X_test).all()):
        raise ValueError("Non-finite values detected in extracted image embeddings.")
    return X_train, X_test, y_train, y_test


def build_pipeline(cfg: dict) -> Pipeline:
    """Construct a leakage-free sklearn Pipeline: scaler -> PCA -> traditional classifier."""
    seed = int(cfg.get("seed", 42))

    scaler_cfg = cfg.get("scaler") or {"type": "standard"}
    scaler_type = scaler_cfg.get("type", "standard")
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        feature_range = tuple(scaler_cfg.get("feature_range", [0, 1]))
        scaler = MinMaxScaler(feature_range=feature_range)
    elif scaler_type in {"none", None}:
        scaler = "passthrough"
    else:
        raise ValueError(f"Unsupported scaler.type={scaler_type!r}; expected 'standard', 'minmax', or 'none'.")

    pca_cfg = cfg.get("pca") or {}
    variance = pca_cfg.get("variance")
    if variance is None:
        pca = "passthrough"
    elif isinstance(variance, float) and 0.0 < variance < 1.0:
        pca = PCA(n_components=variance, svd_solver="full", random_state=seed)
    elif isinstance(variance, int) and variance >= 1:
        pca = PCA(n_components=variance, random_state=seed)
    else:
        raise ValueError(f"Unsupported pca.variance={variance!r}; expected null, float in (0, 1), or positive int.")

    model_cfg = cfg.get("model") or {"type": "lr"}
    kind = model_cfg.get("type", "lr")
    class_weight = model_cfg.get("class_weight")

    if kind == "lr":
        model = LogisticRegression(
            tol=float(model_cfg.get("tol", 1e-4)),
            max_iter=int(model_cfg.get("max_iter", 1500)),
            class_weight=class_weight,
            random_state=seed,
        )
    elif kind == "svm":
        model = LinearSVC(
            dual=bool(model_cfg.get("dual", True)),
            tol=float(model_cfg.get("tol", 1e-2)),
            max_iter=int(model_cfg.get("max_iter", 800)),
            class_weight=class_weight,
            random_state=seed,
        )
    elif kind == "rbf_svm":
        model = SVC(
            kernel="rbf",
            gamma=model_cfg.get("gamma", "scale"),
            tol=float(model_cfg.get("tol", 1e-2)),
            cache_size=float(model_cfg.get("cache_size", 500)),
            max_iter=int(model_cfg.get("max_iter", -1)),
            class_weight=class_weight,
            random_state=seed,
        )
    elif kind == "rf":
        max_samples = model_cfg.get("max_samples", 0.5)
        model = RandomForestClassifier(
            n_estimators=int(model_cfg.get("n_estimators", 100)),
            min_samples_leaf=int(model_cfg.get("min_samples_leaf", 3)),
            max_samples=float(max_samples) if max_samples is not None else None,
            n_jobs=int(model_cfg.get("n_jobs", 1)),
            class_weight=class_weight,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported image classifier {kind!r}; expected 'lr', 'svm', 'rbf_svm', or 'rf'.")

    return Pipeline(
        [
            ("scaler", scaler),
            ("pca", pca),
            ("model", model),
        ]
    )
