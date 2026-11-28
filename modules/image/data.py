"""EuroSAT RGB dataset acquisition, indexing, and deterministic stratified splitting."""

from __future__ import annotations

import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from modules.common.download import DATA_DIR, download, extract
from modules.common.runner import split

EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EUROSAT_FILENAME = "EuroSAT_RGB.zip"
EXPECTED_CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
EXPECTED_TOTAL_IMAGES = 27000
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

_DF_CACHE: dict[Path, pd.DataFrame] = {}


def _locate_class_root(base_dir: Path) -> Path | None:
    """Locate the directory whose direct children are the 10 EuroSAT class folders (max depth 2)."""
    if not base_dir.exists():
        return None
    expected = set(EXPECTED_CLASSES)
    level1 = [d for d in base_dir.iterdir() if d.is_dir()]
    level2 = [sub for d in level1 for sub in d.iterdir() if sub.is_dir()]
    for candidate in (base_dir, *level1, *level2):
        child_names = {d.name for d in candidate.iterdir() if d.is_dir()}
        if expected.issubset(child_names):
            return candidate
    return None


def _count_images(class_root: Path) -> int:
    total = 0
    for cls_name in EXPECTED_CLASSES:
        cls_dir = class_root / cls_name
        if not cls_dir.is_dir():
            return 0
        total += sum(1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    return total


def _download_public(url: str, filename: str, dest_dir: Path = DATA_DIR, timeout: int = 300) -> Path:
    """Stream archive in 1 MB chunks with progress logging (Zenodo blocks bare 'Mozilla/5.0')."""
    dest = Path(dest_dir) / filename
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / f"{dest.name}.part"
    chunk_bytes = 1024 * 1024  # 1 MiB
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(part, "wb") as out_f:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            next_mark = 20 * chunk_bytes
            while True:
                buf = response.read(chunk_bytes)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
                if downloaded >= next_mark or (total and downloaded >= total):
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    pct = f" ({100.0 * downloaded / total:.0f}%)" if total else ""
                    print(f"[download] {downloaded / 1e6:.1f} MB{pct} at {downloaded / 1e6 / elapsed:.1f} MB/s")
                    next_mark += 20 * chunk_bytes
        part.replace(dest)
        return dest
    except urllib.error.HTTPError:
        if part.exists():
            part.unlink()
        return download(url, filename, dest_dir=dest_dir, timeout=timeout)


def ensure_eurosat(cfg: dict | None = None) -> Path:
    """Download and extract EuroSAT RGB from its public Zenodo URL if not already present."""
    data_cfg = (cfg or {}).get("data") or {}
    explicit_root = data_cfg.get("root")
    if explicit_root:
        resolved = _locate_class_root(Path(explicit_root))
        if resolved is None:
            raise FileNotFoundError(f"Could not find EuroSAT class folders under {explicit_root}")
        return resolved

    url = data_cfg.get("url", EUROSAT_URL)
    filename = data_cfg.get("filename", EUROSAT_FILENAME)
    extract_dir = DATA_DIR / Path(filename).stem

    if extract_dir.resolve() in _DF_CACHE:
        return extract_dir.resolve()

    class_root = _locate_class_root(extract_dir)
    if class_root is not None and (class_root.resolve() in _DF_CACHE or _count_images(class_root) == EXPECTED_TOTAL_IMAGES):
        return class_root

    archive = _download_public(url, filename, dest_dir=DATA_DIR, timeout=300)
    print(f"[extract] Extracting {archive.name} ...")
    extract(archive, dest_dir=extract_dir)
    class_root = _locate_class_root(extract_dir)
    if class_root is None:
        raise RuntimeError(f"Extracted {archive}, but could not find the 10 EuroSAT class folders.")
    count = _count_images(class_root)
    if count != EXPECTED_TOTAL_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_IMAGES} EuroSAT images, found {count} in {class_root}.")
    return class_root


def build_dataframe(class_root: Path | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Return a cached, deterministically ordered DataFrame of image paths and class labels."""
    root = (Path(class_root) if class_root is not None else ensure_eurosat(cfg)).resolve()
    cached = _DF_CACHE.get(root)
    if cached is not None:
        return cached

    rows = []
    for label_id, label in enumerate(EXPECTED_CLASSES):
        cls_dir = root / label
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing EuroSAT class folder: {cls_dir}")
        files = sorted(
            (p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: p.name,
        )
        for img_path in files:
            rows.append(
                {
                    "path": str(img_path),
                    "rel_path": f"{label}/{img_path.name}",
                    "label": label,
                    "label_id": label_id,
                }
            )
    df = pd.DataFrame(rows)
    if len(df) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TOTAL_IMAGES} rows, got {len(df)}")
    _DF_CACHE[root] = df
    return df


def get_splits(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform the single deterministic stratified 80/20 split, plus optional subsampling."""
    df = build_dataframe(cfg=cfg)
    seed = int(cfg.get("seed", 42))
    data_cfg = cfg.get("data") or {}
    test_size = float(data_cfg.get("test_size", 0.2))

    train_df, test_df, _, _ = split(df, df["label"], seed=seed, test_size=test_size)

    subsample = cfg.get("subsample")
    if subsample is not None and int(subsample) < len(train_df):
        train_df, _ = train_test_split(
            train_df,
            train_size=int(subsample),
            random_state=seed,
            stratify=train_df["label"],
        )

    test_subsample = data_cfg.get("test_subsample")
    if test_subsample is not None and int(test_subsample) < len(test_df):
        test_df, _ = train_test_split(
            test_df,
            train_size=int(test_subsample),
            random_state=seed,
            stratify=test_df["label"],
        )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
