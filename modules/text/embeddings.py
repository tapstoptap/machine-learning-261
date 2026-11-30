"""Frozen MiniLM embedding extraction, persistence, cache validation, and classification (T2-04)."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from modules.common import ROOT
from modules.common.features import feature_path, load_features, save_features
from modules.text.data import load_ag_news

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_SEQ_LENGTH = 256
DEFAULT_FEATURE_TASK = "text"
DEFAULT_FEATURE_PREFIX = "ag_news_minilm"
DEFAULT_SMOKE_PREFIX = "ag_news_minilm_smoke"
EXPECTED_MODEL_DIMS: dict[str, int] = {
    DEFAULT_MODEL_NAME: 384,
}
REAL_ENCODER_KIND = "sentence_transformer"
FIXTURE_ENCODER_KIND = "fixture"


class CacheMismatchError(ValueError):
    """Raised when persisted embedding arrays or metadata do not match the current config/data."""


def merge_text_config(
    data_cfg: dict[str, Any],
    emb_cfg: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Combine shared data/cleaning config with MiniLM embedding experiment config.

    When ``smoke=True``, applies ``data_cfg["smoke"]`` overrides and switches
    ``embeddings.feature_prefix`` to ``smoke_prefix`` so smoke artifacts never
    overwrite report-profile embeddings.
    """
    merged = copy.deepcopy(data_cfg)
    smoke_overrides = merged.pop("smoke", None)
    if smoke and isinstance(smoke_overrides, dict):
        for key, value in smoke_overrides.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = copy.deepcopy(value)

    for key, value in emb_cfg.items():
        merged[key] = copy.deepcopy(value)

    if smoke:
        emb_section = merged.setdefault("embeddings", {})
        base_prefix = emb_section.get("feature_prefix", DEFAULT_FEATURE_PREFIX)
        emb_section["feature_prefix"] = emb_section.get("smoke_prefix", f"{base_prefix}_smoke")
        merged["is_smoke"] = True

    return merged


def resolve_device(device: str | None = "auto") -> str:
    """Resolve ``'auto'`` to ``'cuda'`` when available, otherwise ``'cpu'``."""
    if device is None or str(device).lower() == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return str(device)


def _embedding_settings(cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = cfg or {}
    emb = dict(cfg.get("embeddings") or {})
    return {
        "model_name": str(emb.get("model_name", DEFAULT_MODEL_NAME)),
        "batch_size": int(emb.get("batch_size", DEFAULT_BATCH_SIZE)),
        "device": str(emb.get("device", "auto")),
        "max_seq_length": int(emb.get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH)),
        "normalize_embeddings": bool(emb.get("normalize_embeddings", False)),
        "dtype": str(emb.get("dtype", "float32")),
        "feature_task": str(emb.get("feature_task", DEFAULT_FEATURE_TASK)),
        "feature_prefix": str(emb.get("feature_prefix", DEFAULT_FEATURE_PREFIX)),
    }


def _metadata_path(task: str, prefix: str) -> Path:
    return feature_path(task, f"{prefix}_metadata").with_suffix(".json")


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _implementation_sha256() -> str:
    """Fingerprint cleaning and loader source files so code changes invalidate cached embeddings."""
    h = hashlib.sha256()
    for rel_path in ("modules/text/cleaning.py", "modules/text/data.py"):
        p = ROOT / rel_path
        h.update(rel_path.encode("utf-8"))
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def _is_real_sentence_transformer(model: Any) -> bool:
    """Return True only when ``model`` is an instance of SentenceTransformer."""
    try:
        from sentence_transformers import SentenceTransformer

        return isinstance(model, SentenceTransformer)
    except ImportError:
        return False


def _load_metadata_json(meta_path: Path) -> dict[str, Any]:
    """Read and validate cache metadata JSON as a dictionary."""
    try:
        raw_text = meta_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CacheMismatchError(f"Failed to read cache metadata at {meta_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise CacheMismatchError(
            f"Malformed cache metadata at {meta_path}: expected JSON object, got {type(data).__name__}"
        )
    return data


def _load_npy_checked(task: str, name: str) -> np.ndarray:
    """Load a persisted .npy array, routing unreadable or corrupt files through CacheMismatchError."""
    path = feature_path(task, name)
    try:
        arr = load_features(task, name)
    except (OSError, ValueError, EOFError) as exc:
        raise CacheMismatchError(f"Unreadable cached embedding array at {path}: {exc}") from exc
    if not isinstance(arr, np.ndarray):
        raise CacheMismatchError(
            f"Invalid cached embedding object at {path}: expected ndarray, got {type(arr).__name__}"
        )
    return arr


def load_encoder(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    device: str | None = "auto",
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    encoder_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Load the frozen SentenceTransformer (or test factory) and record load time separately."""
    resolved_device = resolve_device(device)
    t0 = time.perf_counter()

    if encoder_factory is not None:
        model = encoder_factory(
            model_name=model_name,
            device=resolved_device,
            max_seq_length=int(max_seq_length),
        )
        encoder_kind = FIXTURE_ENCODER_KIND
    else:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required to load the MiniLM encoder. "
                "Install it with `pip install sentence-transformers`."
            ) from exc

        model = SentenceTransformer(model_name, device=resolved_device)
        encoder_kind = REAL_ENCODER_KIND if _is_real_sentence_transformer(model) else FIXTURE_ENCODER_KIND

    if hasattr(model, "max_seq_length"):
        model.max_seq_length = int(max_seq_length)
    if hasattr(model, "eval") and callable(model.eval):
        model.eval()
    if hasattr(model, "parameters") and callable(model.parameters):
        for param in model.parameters():
            param.requires_grad = False

    load_time_s = time.perf_counter() - t0
    return {
        "model": model,
        "model_name": model_name,
        "encoder_kind": encoder_kind,
        "device": resolved_device,
        "max_seq_length": int(getattr(model, "max_seq_length", max_seq_length)),
        "load_time_s": float(load_time_s),
    }


def encode_texts(
    texts: list[str] | tuple[str, ...],
    encoder: Any,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    normalize_embeddings: bool = False,
    show_progress_bar: bool = False,
) -> tuple[np.ndarray, float]:
    """Encode texts in batches as contiguous float32 numpy arrays and record encode time."""
    text_list = list(texts)
    t0 = time.perf_counter()
    raw = encoder.encode(
        text_list,
        batch_size=int(batch_size),
        normalize_embeddings=bool(normalize_embeddings),
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    encode_time_s = time.perf_counter() - t0

    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}")
    if arr.shape[0] != len(text_list):
        raise ValueError(
            f"Encoder returned {arr.shape[0]} rows for {len(text_list)} input texts"
        )
    return np.ascontiguousarray(arr, dtype=np.float32), float(encode_time_s)


def extract_features(
    cfg: dict[str, Any] | None,
    X: list[str] | tuple[str, ...],
    *,
    encoder: Any | None = None,
    encoder_factory: Callable[..., Any] | None = None,
) -> np.ndarray:
    """Extract float32 MiniLM embeddings for a sequence of texts using config settings."""
    settings = _embedding_settings(cfg)
    if encoder is None:
        loaded = load_encoder(
            settings["model_name"],
            device=settings["device"],
            max_seq_length=settings["max_seq_length"],
            encoder_factory=encoder_factory,
        )
        encoder = loaded["model"]

    emb, _ = encode_texts(
        X,
        encoder,
        batch_size=settings["batch_size"],
        normalize_embeddings=settings["normalize_embeddings"],
    )
    return emb


def build_cache_fingerprint(
    cfg: dict[str, Any] | None,
    dataset: dict[str, Any],
    *,
    device: str | None = None,
    encoder_kind: str = REAL_ENCODER_KIND,
) -> dict[str, Any]:
    """Build the deterministic cache fingerprint covering source files, order, cleaning, and encoder."""
    settings = _embedding_settings(cfg)
    meta = dataset["metadata"]

    splits_info: dict[str, Any] = {}
    for split_name in ("train", "test"):
        df = dataset[split_name]
        row_ids = df["row_index"].to_numpy(dtype=np.int64)
        labels = df["label"].to_numpy(dtype=np.int64)
        splits_info[split_name] = {
            "count": int(len(df)),
            "row_index_sha256": _array_sha256(row_ids),
            "label_sha256": _array_sha256(labels),
            "row_index_head": row_ids[:5].tolist(),
            "row_index_tail": row_ids[-5:].tolist(),
        }

    return {
        "dataset": meta["dataset"],
        "source_sha256": dict(meta["sha256"]),
        "seed": int(meta["seed"]),
        "train_size": int(meta["train_size"]),
        "test_size": int(meta["test_size"]),
        "splits": splits_info,
        "preprocessing": {
            "cleaning_enabled": bool(meta["cleaning_enabled"]),
            "cleaning_params": dict(meta["cleaning_params"]),
            "implementation_sha256": _implementation_sha256(),
        },
        "encoder": {
            "model_name": settings["model_name"],
            "encoder_kind": encoder_kind,
            "batch_size": settings["batch_size"],
            "device": device if device is not None else settings["device"],
            "max_seq_length": settings["max_seq_length"],
            "normalize_embeddings": settings["normalize_embeddings"],
            "dtype": settings["dtype"],
            "frozen": True,
        },
    }


def save_embeddings(
    cfg: dict[str, Any] | None,
    dataset: dict[str, Any],
    X_train_emb: np.ndarray,
    X_test_emb: np.ndarray,
    *,
    timings: dict[str, float] | None = None,
    resolved_device: str | None = None,
    encoder_kind: str = REAL_ENCODER_KIND,
) -> dict[str, Path]:
    """Persist float32 train/test embeddings via common.features and write cache metadata."""
    settings = _embedding_settings(cfg)
    task = settings["feature_task"]
    prefix = settings["feature_prefix"]

    train_arr = np.ascontiguousarray(X_train_emb, dtype=np.float32)
    test_arr = np.ascontiguousarray(X_test_emb, dtype=np.float32)

    train_path = save_features(task, f"{prefix}_train", train_arr)
    test_path = save_features(task, f"{prefix}_test", test_arr)

    record = build_cache_fingerprint(
        cfg,
        dataset,
        device=resolved_device,
        encoder_kind=encoder_kind,
    )
    record["splits"]["train"]["shape"] = list(train_arr.shape)
    record["splits"]["train"]["dtype"] = str(train_arr.dtype)
    record["splits"]["train"]["array_sha256"] = _array_sha256(train_arr)
    record["splits"]["test"]["shape"] = list(test_arr.shape)
    record["splits"]["test"]["dtype"] = str(test_arr.dtype)
    record["splits"]["test"]["array_sha256"] = _array_sha256(test_arr)
    record["files"] = {
        "train": str(train_path),
        "test": str(test_path),
    }
    if timings is not None:
        record["timings_s"] = dict(timings)

    meta_path = _metadata_path(task, prefix)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return {"train": train_path, "test": test_path, "metadata": meta_path}


def _compare_cache_metadata(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Return human-readable mismatch descriptions between expected and cached metadata."""
    mismatches: list[str] = []

    for key in ("dataset", "source_sha256", "seed", "train_size", "test_size", "preprocessing"):
        if actual.get(key) != expected.get(key):
            mismatches.append(f"{key} mismatch: cached={actual.get(key)!r} expected={expected.get(key)!r}")

    raw_enc = actual.get("encoder")
    actual_enc = raw_enc if isinstance(raw_enc, dict) else {}
    expected_enc = expected.get("encoder") or {}
    if not isinstance(raw_enc, dict):
        mismatches.append(f"encoder metadata malformed: expected dict, got {type(raw_enc).__name__}")
    else:
        for enc_key in ("model_name", "encoder_kind", "max_seq_length", "normalize_embeddings", "dtype", "frozen"):
            if actual_enc.get(enc_key) != expected_enc.get(enc_key):
                mismatches.append(
                    f"encoder.{enc_key} mismatch: cached={actual_enc.get(enc_key)!r} "
                    f"expected={expected_enc.get(enc_key)!r}"
                )

    raw_splits = actual.get("splits")
    expected_splits = expected.get("splits") or {}
    if not isinstance(raw_splits, dict):
        mismatches.append(f"splits metadata malformed: expected dict, got {type(raw_splits).__name__}")
    else:
        for split_name in ("train", "test"):
            a_split_raw = raw_splits.get(split_name)
            if not isinstance(a_split_raw, dict):
                mismatches.append(
                    f"splits.{split_name} malformed: expected dict, got {type(a_split_raw).__name__}"
                )
                continue
            e_split = expected_splits.get(split_name) or {}
            for split_key in ("count", "row_index_sha256", "label_sha256"):
                if a_split_raw.get(split_key) != e_split.get(split_key):
                    mismatches.append(
                        f"splits.{split_name}.{split_key} mismatch: "
                        f"cached={a_split_raw.get(split_key)!r} expected={e_split.get(split_key)!r}"
                    )
    return mismatches


def validate_cache(
    cfg: dict[str, Any] | None,
    dataset: dict[str, Any],
    *,
    X_train_emb: np.ndarray | None = None,
    X_test_emb: np.ndarray | None = None,
    allow_fixture: bool = False,
) -> dict[str, Any]:
    """Validate persisted .npy files and metadata against the current config and loader records."""
    settings = _embedding_settings(cfg)
    task = settings["feature_task"]
    prefix = settings["feature_prefix"]

    train_path = feature_path(task, f"{prefix}_train")
    test_path = feature_path(task, f"{prefix}_test")
    meta_path = _metadata_path(task, prefix)

    missing = [str(p) for p in (train_path, test_path, meta_path) if not p.exists()]
    if missing:
        raise CacheMismatchError(f"Missing cached embedding files: {missing}")

    cached_meta = _load_metadata_json(meta_path)
    expected_kind = FIXTURE_ENCODER_KIND if allow_fixture else REAL_ENCODER_KIND
    expected = build_cache_fingerprint(cfg, dataset, encoder_kind=expected_kind)
    mismatches = _compare_cache_metadata(expected, cached_meta)

    if X_train_emb is None:
        X_train_emb = _load_npy_checked(task, f"{prefix}_train")
    if X_test_emb is None:
        X_test_emb = _load_npy_checked(task, f"{prefix}_test")

    expected_dim = None if allow_fixture else EXPECTED_MODEL_DIMS.get(settings["model_name"])
    raw_splits = cached_meta.get("splits") if isinstance(cached_meta.get("splits"), dict) else {}

    for split_name, arr, df in (
        ("train", X_train_emb, dataset["train"]),
        ("test", X_test_emb, dataset["test"]),
    ):
        if arr.dtype != np.float32:
            mismatches.append(f"{split_name} dtype mismatch: cached={arr.dtype} expected=float32")
        if arr.ndim != 2:
            mismatches.append(f"{split_name} ndim mismatch: cached={arr.ndim} expected=2")
        if arr.shape[0] != len(df):
            mismatches.append(
                f"{split_name} row count mismatch: cached={arr.shape[0]} loader={len(df)}"
            )
        if expected_dim is not None and arr.ndim == 2 and arr.shape[1] != expected_dim:
            mismatches.append(
                f"{split_name} embedding dim mismatch: cached={arr.shape[1]} expected={expected_dim}"
            )
        split_meta = raw_splits.get(split_name) if isinstance(raw_splits.get(split_name), dict) else {}
        cached_hash = split_meta.get("array_sha256")
        if not isinstance(cached_hash, str) or not cached_hash:
            mismatches.append(f"{split_name} missing array_sha256 in metadata")
        elif _array_sha256(arr) != cached_hash:
            mismatches.append(f"{split_name} .npy content hash does not match metadata")

    if X_train_emb.ndim == 2 and X_test_emb.ndim == 2 and X_train_emb.shape[1] != X_test_emb.shape[1]:
        mismatches.append(
            f"embedding dimension mismatch: train={X_train_emb.shape[1]} test={X_test_emb.shape[1]}"
        )

    if mismatches:
        raise CacheMismatchError("Embedding cache validation failed:\n- " + "\n- ".join(mismatches))

    return cached_meta


def load_saved_embeddings(
    cfg: dict[str, Any] | None,
    dataset: dict[str, Any] | None = None,
    *,
    strict: bool = True,
    allow_fixture: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Reload persisted float32 train/test embeddings and validate alignment with loader records."""
    if dataset is None:
        dataset = load_ag_news(cfg)

    settings = _embedding_settings(cfg)
    task = settings["feature_task"]
    prefix = settings["feature_prefix"]

    train_path = feature_path(task, f"{prefix}_train")
    test_path = feature_path(task, f"{prefix}_test")
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Expected cached embeddings at {train_path} and {test_path}")

    X_train = _load_npy_checked(task, f"{prefix}_train")
    X_test = _load_npy_checked(task, f"{prefix}_test")

    if strict:
        cached_meta = validate_cache(
            cfg,
            dataset,
            X_train_emb=X_train,
            X_test_emb=X_test,
            allow_fixture=allow_fixture,
        )
    else:
        meta_path = _metadata_path(task, prefix)
        cached_meta = _load_metadata_json(meta_path) if meta_path.exists() else {}
        if X_train.shape[0] != len(dataset["train"]) or X_test.shape[0] != len(dataset["test"]):
            raise CacheMismatchError("Row count mismatch between cached .npy arrays and loader records")

    y_train = dataset["train"]["label"].to_numpy(dtype=np.int64)
    y_test = dataset["test"]["label"].to_numpy(dtype=np.int64)
    return X_train, X_test, y_train, y_test, cached_meta


def extract_and_save_embeddings(
    cfg: dict[str, Any] | None = None,
    *,
    dataset: dict[str, Any] | None = None,
    encoder: Any | None = None,
    encoder_factory: Callable[..., Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Load or regenerate MiniLM embeddings, saving float32 .npy files and metadata under features/text/."""
    if dataset is None:
        dataset = load_ag_news(cfg)

    using_custom_encoder = encoder is not None or encoder_factory is not None
    allow_fixture_cache = (
        encoder_factory is not None
        or (encoder is not None and not _is_real_sentence_transformer(encoder))
    )

    if not force:
        try:
            X_train, X_test, y_train, y_test, cached_meta = load_saved_embeddings(
                cfg,
                dataset,
                strict=True,
                allow_fixture=allow_fixture_cache,
            )
            return {
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "metadata": cached_meta,
                "cache_hit": True,
            }
        except (FileNotFoundError, CacheMismatchError):
            pass

    settings = _embedding_settings(cfg)
    if not using_custom_encoder:
        loaded = load_encoder(
            settings["model_name"],
            device=settings["device"],
            max_seq_length=settings["max_seq_length"],
            encoder_factory=None,
        )
        encoder_obj = loaded["model"]
        model_load_s = loaded["load_time_s"]
        resolved_device = loaded["device"]
        encoder_kind = loaded["encoder_kind"]
    elif encoder is None:
        loaded = load_encoder(
            settings["model_name"],
            device=settings["device"],
            max_seq_length=settings["max_seq_length"],
            encoder_factory=encoder_factory,
        )
        encoder_obj = loaded["model"]
        model_load_s = loaded["load_time_s"]
        resolved_device = loaded["device"]
        encoder_kind = loaded["encoder_kind"]
    else:
        encoder_obj = encoder
        model_load_s = 0.0
        resolved_device = resolve_device(settings["device"])
        encoder_kind = (
            REAL_ENCODER_KIND if _is_real_sentence_transformer(encoder_obj) else FIXTURE_ENCODER_KIND
        )

    X_train, encode_train_s = encode_texts(
        dataset["train"]["text"].tolist(),
        encoder_obj,
        batch_size=settings["batch_size"],
        normalize_embeddings=settings["normalize_embeddings"],
    )
    X_test, encode_test_s = encode_texts(
        dataset["test"]["text"].tolist(),
        encoder_obj,
        batch_size=settings["batch_size"],
        normalize_embeddings=settings["normalize_embeddings"],
    )

    timings = {
        "model_load_s": float(model_load_s),
        "encode_train_s": float(encode_train_s),
        "encode_test_s": float(encode_test_s),
        "encode_total_s": float(encode_train_s + encode_test_s),
    }
    paths = save_embeddings(
        cfg,
        dataset,
        X_train,
        X_test,
        timings=timings,
        resolved_device=resolved_device,
        encoder_kind=encoder_kind,
    )
    saved_meta = _load_metadata_json(paths["metadata"])
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": dataset["train"]["label"].to_numpy(dtype=np.int64),
        "y_test": dataset["test"]["label"].to_numpy(dtype=np.int64),
        "metadata": saved_meta,
        "paths": paths,
        "cache_hit": False,
    }


def load_data(
    cfg: dict[str, Any] | None = None,
    *,
    regenerate: bool = False,
    encoder_factory: Callable[..., Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Runner adapter returning ``(X_train, X_test, y_train, y_test)`` from persisted .npy files.

    Always reloads the saved ``features/text/*.npy`` arrays and validates row counts,
    sample order, and labels against ``load_ag_news(cfg)``. Set ``regenerate=True``
    to extract missing or stale caches before reloading. Fixture caches are rejected
    unless ``encoder_factory`` is explicitly supplied.
    """
    dataset = load_ag_news(cfg)
    allow_fixture = encoder_factory is not None
    if regenerate:
        extract_and_save_embeddings(cfg, dataset=dataset, encoder_factory=encoder_factory)

    X_train, X_test, y_train, y_test, _ = load_saved_embeddings(
        cfg,
        dataset,
        strict=True,
        allow_fixture=allow_fixture,
    )
    return X_train, X_test, y_train, y_test


def _scalar_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if not isinstance(v, list)}


def build_pipeline(cfg: dict[str, Any]):
    """Build an unfitted sklearn Pipeline with classifier step ``"model"`` for MiniLM embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    seed = int(cfg.get("seed", 42))
    model_cfg = cfg.get("model") or {}
    model_type = str(model_cfg.get("type", "lr")).lower()
    params = _scalar_params(model_cfg.get("params") or {})

    if model_type in {"lr", "logistic_regression"}:
        params.setdefault("max_iter", 1000)
        params.setdefault("random_state", seed)
        estimator = LogisticRegression(**params)
    elif model_type in {"svm", "linear_svc", "linear_svm"}:
        params.setdefault("max_iter", 2000)
        params.setdefault("random_state", seed)
        estimator = LinearSVC(**params)
    else:
        raise ValueError(f"Unsupported MiniLM classifier type: {model_type!r}")

    return Pipeline([("model", estimator)])


def run_train_cv(
    cfg: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    scoring: str = "f1_macro",
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run train-only 5-fold StratifiedKFold GridSearchCV (seed=42) on reloaded embeddings."""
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
