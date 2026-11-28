"""Bank Marketing T1. All learned transformations are fitted inside CV folds."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from modules.common import ROOT
from modules.common.download import download
from modules.common.runner import split

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate",
           "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]


def read_raw(cfg):
    """Use an explicit local CSV, or download and read the nested public archive."""
    path = cfg.get("data", {}).get("path")
    if path:
        frame = pd.read_csv(path, sep=";")
    else:
        archive = download(DATA_URL, "bank-marketing.zip")
        with zipfile.ZipFile(archive) as outer:
            nested = next(n for n in outer.namelist() if n.endswith("bank-additional.zip"))
            with zipfile.ZipFile(io.BytesIO(outer.read(nested))) as inner:
                name = next(n for n in inner.namelist() if n.endswith("bank-additional-full.csv"))
                with inner.open(name) as stream:
                    frame = pd.read_csv(stream, sep=";")
    expected = set(NUMERIC + CATEGORICAL + ["duration", "y"])
    if set(frame.columns) != expected or frame.empty:
        raise ValueError("Expected the 20-input bank-additional-full schema and target y")
    if not frame.y.isin(["no", "yes"]).all():
        raise ValueError("Target y must contain only no/yes")
    return frame


def load_data(cfg):
    """Drop exact raw duplicates; keep identical usable predictors in one split.

    Identical predictors can have different labels (different clients). Retain
    these observations, grouping them to prevent overlap across partitions.
    """
    frame = read_raw(cfg).drop_duplicates().drop(columns="duration")
    predictors = NUMERIC + CATEGORICAL
    X = frame[predictors]
    y = frame.y.map({"no": 0, "yes": 1}).astype("int64")
    seed = cfg.get("seed", 42)
    test_size = cfg.get("data", {}).get("test_size", 0.2)
    folds = round(1 / test_size)
    if not np.isclose(1 / folds, test_size):
        raise ValueError("Grouped split requires test_size=1/n (default 0.2)")
    train_ids, test_ids = next(StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed).split(X, y, predictor_groups(X)))
    X_train, X_test = X.iloc[train_ids], X.iloc[test_ids]
    y_train, y_test = y.iloc[train_ids], y.iloc[test_ids]
    # Team notebook contract; legacy configs remain readable when the key is absent.
    size = cfg.get("subsample", cfg.get("data", {}).get("train_size"))
    if size is not None and size < len(X_train):
        X_train, _, y_train, _ = split(X_train, y_train, seed=seed,
                                     test_size=len(X_train) - int(size))
    return X_train, X_test, y_train, y_test


def predictor_groups(X):
    """Deterministic group IDs from usable predictors, excluding target/duration."""
    return pd.util.hash_pandas_object(X[NUMERIC + CATEGORICAL], index=False).to_numpy()


class BankCleaner(TransformerMixin, BaseEstimator):
    """Stateless domain rules; safe when called independently on any split."""

    def __init__(self, unknown="impute", pdays_flag=True):
        self.unknown = unknown
        self.pdays_flag = pdays_flag

    def fit(self, X, y=None):
        if self.unknown not in {"impute", "category"}:
            raise ValueError("unknown must be impute or category")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = X.drop(columns=["duration"], errors="ignore").copy()
        never = out.pdays.eq(999) | out.pdays.isna()
        if self.pdays_flag:
            out["previously_contacted"] = (~never).astype(float)
        # 0 is a neutral placeholder, disambiguated by the contact flag.
        out["pdays"] = out.pdays.mask(never, 0)
        if self.unknown == "impute":
            out[CATEGORICAL] = out[CATEGORICAL].replace("unknown", np.nan)
        return out


def build_pipeline(cfg):
    preprocessing = cfg.get("preprocessing", {})
    unknown = preprocessing.get("unknown", "impute")
    flag = preprocessing.get("pdays_flag", True)
    scaler_cfg = cfg.get("scaler", {"type": "standard"})
    if scaler_cfg["type"] == "standard":
        scaler = StandardScaler()
    elif scaler_cfg["type"] == "minmax":
        scaler = MinMaxScaler(feature_range=tuple(scaler_cfg.get("feature_range", [0, 1])))
    else:
        raise ValueError("scaler.type must be standard or minmax")
    imputer = cfg.get("imputer", {})
    numeric = Pipeline([("imputer", SimpleImputer(strategy=imputer.get("num", "median"))),
                        ("scaler", scaler)])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy=imputer.get("cat", "most_frequent"))),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC + (["previously_contacted"] if flag else [])),
        ("categorical", categorical, CATEGORICAL),
    ], sparse_threshold=0)
    variance = cfg.get("pca", {}).get("variance")
    pca = "passthrough" if variance is None else PCA(n_components=variance, svd_solver="full")
    seed = cfg.get("seed", 42)
    kind = cfg["model"]["type"]
    weight = cfg["model"].get("class_weight")
    if kind == "lr":
        model = LogisticRegression(max_iter=1500, class_weight=weight, random_state=seed)
    elif kind == "svm":
        model = LinearSVC(dual=False, max_iter=10000, class_weight=weight, random_state=seed)
    elif kind == "rf":
        model = RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=3,
                                       n_jobs=1, class_weight=weight, random_state=seed)
    elif kind == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150,
                              early_stopping=True, validation_fraction=0.15,
                              n_iter_no_change=12, random_state=seed)
    else:
        raise ValueError(f"Unsupported tabular model: {kind}")
    return Pipeline([("clean", BankCleaner(unknown, flag)), ("preprocess", columns),
                     ("pca", pca), ("model", model)])


def extract_features(cfg, X):
    """Fit on training rows only, transform X and save a named .npy artifact.

    For repeated calls use export_features with an already fitted pipeline.
    cfg['feature_name'] distinguishes standalone outputs (default: extracted).
    """
    X_train, _, y_train, _ = load_data(cfg)
    transformer = build_pipeline(cfg)[:-1].fit(X_train, y_train)
    result = transformer.transform(X).astype("float32")
    directory = ROOT / "features" / "tabular"
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"{cfg.get('feature_name', 'extracted')}.npy", result)
    return result


def export_features(fitted_pipeline, splits, directory, cfg):
    """Save train/test vectors, labels, source row IDs and provenance."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = splits
    manifest = {"config": cfg, "files": {}, "fit_split": "train only",
                "target": {"no": 0, "yes": 1}}
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        values = {f"X_{name}": fitted_pipeline[:-1].transform(X).astype("float32"),
                  f"y_{name}": y.to_numpy(), f"row_ids_{name}": X.index.to_numpy()}
        for key, value in values.items():
            path = directory / f"{key}.npy"
            np.save(path, value)
            manifest["files"][path.name] = {"shape": list(value.shape), "bytes": path.stat().st_size}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
