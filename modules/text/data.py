"""Shared AG News dataset loader and deterministic stratified sampler."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from modules.common import ROOT
from modules.common.download import download
from modules.text.cleaning import clean_records

AG_NEWS_URLS: dict[str, str] = {
    "train": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet",
}

AG_NEWS_FILENAMES: dict[str, str] = {
    "train": "ag_news_train.parquet",
    "test": "ag_news_test.parquet",
}

LABEL_NAMES: dict[int, str] = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

REQUIRED_COLUMNS = ("text", "label")
VALID_LABELS = frozenset(LABEL_NAMES)


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_split_df(df: pd.DataFrame, split: str) -> None:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{split}: missing required columns {missing_cols}")

    if df["text"].isna().any():
        raise ValueError(f"{split}: contains null text values")
    if (df["text"].astype(str).str.strip() == "").any():
        raise ValueError(f"{split}: contains blank text values")

    if df["label"].isna().any():
        raise ValueError(f"{split}: contains null label values")
    bad_labels = set(df["label"].unique()) - VALID_LABELS
    if bad_labels:
        raise ValueError(f"{split}: invalid label values {sorted(bad_labels)}")


def _stratified_sample_indices(
    labels: pd.Series, n_samples: int | None, seed: int
) -> np.ndarray:
    """Deterministically sample n_samples stratified by class and sort by row index."""
    n_total = len(labels)
    if n_samples is None or n_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    classes = sorted(int(c) for c in labels.unique())
    n_classes = len(classes)
    base, rem = divmod(n_samples, n_classes)

    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for i, cls in enumerate(classes):
        cls_indices = np.flatnonzero(labels.to_numpy() == cls)
        k = base + (1 if i < rem else 0)
        if k > len(cls_indices):
            raise ValueError(
                f"Requested {k} samples for class {cls}, but only {len(cls_indices)} exist"
            )
        chosen.append(rng.choice(cls_indices, size=k, replace=False))

    # Ascending original Parquet row index preserves canonical row order.
    return np.sort(np.concatenate(chosen)).astype(np.int64)


def _format_records(df: pd.DataFrame, split: str, indices: np.ndarray) -> pd.DataFrame:
    sub = df.iloc[indices]
    return pd.DataFrame(
        {
            "split": split,
            "row_index": indices.astype(np.int64),
            "text": sub["text"].astype(str).to_numpy(),
            "label": sub["label"].astype(np.int64).to_numpy(),
        }
    ).reset_index(drop=True)


def _resolve_data_dir(raw_dir: str | Path | None) -> Path:
    if raw_dir is None:
        return ROOT / "data" / "ag_news"
    p = Path(raw_dir)
    return p if p.is_absolute() else ROOT / p


def load_ag_news(
    cfg: dict[str, Any] | None = None,
    *,
    apply_cleaning: bool | None = None,
) -> dict[str, Any]:
    """Load, validate, sample, and optionally clean AG News train/test splits.

    Returns a dictionary containing:
        - "train": DataFrame with columns ["split", "row_index", "text", "label"]
        - "test": DataFrame with columns ["split", "row_index", "text", "label"]
        - "label_names": dict mapping int label -> class name
        - "metadata": dict with dataset, urls, file paths, sha256 digests,
          seed, requested/actual split sizes, and cleaning settings.
    """
    cfg = cfg or {}
    data_cfg = cfg.get("data", cfg)
    clean_cfg = dict(cfg.get("cleaning", {}))

    data_dir = _resolve_data_dir(data_cfg.get("data_dir"))
    seed = int(cfg.get("seed", data_cfg.get("seed", 42)))
    train_size = data_cfg.get("train_size", 20000)
    test_size = data_cfg.get("test_size", None)

    cfg_cleaning_enabled = bool(clean_cfg.pop("enabled", True))
    cleaning_enabled = cfg_cleaning_enabled if apply_cleaning is None else bool(apply_cleaning)

    paths: dict[str, Path] = {}
    sha256s: dict[str, str] = {}
    raw_dfs: dict[str, pd.DataFrame] = {}

    for split in ("train", "test"):
        path = download(AG_NEWS_URLS[split], AG_NEWS_FILENAMES[split], dest_dir=data_dir)
        paths[split] = path
        sha256s[split] = file_sha256(path)
        df = pd.read_parquet(path)
        _validate_split_df(df, split)
        raw_dfs[split] = df

    train_idx = _stratified_sample_indices(raw_dfs["train"]["label"], train_size, seed)
    test_idx = _stratified_sample_indices(raw_dfs["test"]["label"], test_size, seed)

    train_records = _format_records(raw_dfs["train"], "train", train_idx)
    test_records = _format_records(raw_dfs["test"], "test", test_idx)

    if cleaning_enabled:
        train_records = clean_records(train_records, **clean_cfg)
        test_records = clean_records(test_records, **clean_cfg)

    return {
        "train": train_records,
        "test": test_records,
        "label_names": dict(LABEL_NAMES),
        "metadata": {
            "dataset": "ag_news",
            "urls": dict(AG_NEWS_URLS),
            "files": {k: str(v) for k, v in paths.items()},
            "sha256": sha256s,
            "seed": seed,
            "train_size": len(train_records),
            "test_size": len(test_records),
            "cleaning_enabled": cleaning_enabled,
            "cleaning_params": clean_cfg,
        },
    }


def to_xy(dataset: dict[str, Any]) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Convert load_ag_news() output into (X_train, X_test, y_train, y_test) for runner.py."""
    train_df = dataset["train"]
    test_df = dataset["test"]
    return (
        train_df["text"].tolist(),
        test_df["text"].tolist(),
        train_df["label"].to_numpy(dtype=np.int64),
        test_df["label"].to_numpy(dtype=np.int64),
    )
