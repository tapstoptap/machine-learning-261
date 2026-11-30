"""Exploratory Data Analysis (EDA) helpers and plots for EuroSAT RGB."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from modules.common import ROOT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _inspect_one(args: tuple[str, str, bool]):
    path_str, rel_path, compute_rgb = args
    try:
        raw = Path(path_str).read_bytes()
        digest = hashlib.md5(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as img:
            w, h, mode = img.width, img.height, img.mode
            if compute_rgb:
                arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                px = arr.reshape(-1, 3)
                rgb_stat = (px.sum(axis=0), np.square(px).sum(axis=0), px.shape[0])
            else:
                rgb_stat = None
        return rel_path, digest, (w, h, mode), rgb_stat, False
    except Exception:
        return rel_path, "", (0, 0, ""), None, True


def audit_dataset(df: pd.DataFrame, rgb_sample_per_class: int = 300, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    """Single-pass threaded audit of all 27,000 image headers/hashes and per-class RGB stats."""
    rng = np.random.default_rng(seed)
    rgb_selected: set[int] = set()
    for _, group in df.groupby("label", sort=True):
        n_take = min(len(group), rgb_sample_per_class)
        chosen = rng.choice(group.index.to_numpy(), size=n_take, replace=False)
        rgb_selected.update(int(i) for i in chosen)

    tasks = [
        (row.path, row.rel_path, idx in rgb_selected)
        for idx, row in enumerate(df.itertuples(index=False))
    ]

    sizes: dict[tuple[int, int, str], int] = {}
    corrupted: list[str] = []
    hashes: dict[str, list[str]] = {}
    class_accum: dict[str, list] = {
        label: [np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 0]
        for label in sorted(df["label"].unique())
    }
    labels_list = df["label"].tolist()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, (rel_path, digest, key, rgb_stat, failed) in enumerate(pool.map(_inspect_one, tasks, chunksize=256)):
            if failed:
                corrupted.append(rel_path)
                continue
            hashes.setdefault(digest, []).append(rel_path)
            sizes[key] = sizes.get(key, 0) + 1
            if rgb_stat is not None:
                acc = class_accum[labels_list[idx]]
                acc[0] += rgb_stat[0]
                acc[1] += rgb_stat[1]
                acc[2] += rgb_stat[2]

    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    duplicate_files_count = sum(len(paths) - 1 for paths in duplicate_groups)

    counts = df["label"].value_counts().sort_index()
    rgb_rows = []
    all_means = []
    all_stds = []

    for label in counts.index:
        count = int(counts[label])
        c_sum, c_sq_sum, px_count = class_accum[label]
        mean = c_sum / max(px_count, 1)
        std = np.sqrt(np.maximum(c_sq_sum / max(px_count, 1) - np.square(mean), 0.0))
        all_means.append(mean * count)
        all_stds.append(std * count)
        rgb_rows.append(
            {
                "label": label,
                "count": count,
                "share": round(count / len(df), 4),
                "r_mean": round(float(mean[0]), 4),
                "g_mean": round(float(mean[1]), 4),
                "b_mean": round(float(mean[2]), 4),
                "r_std": round(float(std[0]), 4),
                "g_std": round(float(std[1]), 4),
                "b_std": round(float(std[2]), 4),
            }
        )

    rgb_df = pd.DataFrame(rgb_rows)
    overall_mean = (np.sum(all_means, axis=0) / len(df)).round(4).tolist()
    overall_std = (np.sum(all_stds, axis=0) / len(df)).round(4).tolist()

    summary = {
        "total_images": int(len(df)),
        "num_classes": int(df["label"].nunique()),
        "corrupted_images": len(corrupted),
        "exact_duplicate_files": int(duplicate_files_count),
        "duplicate_groups": duplicate_groups[:20],
        "dimensions_and_modes": [
            {"width": w, "height": h, "mode": m, "count": c}
            for (w, h, m), c in sorted(sizes.items(), key=lambda x: -x[1])
        ],
        "class_min_count": int(counts.min()),
        "class_max_count": int(counts.max()),
        "imbalance_ratio": round(float(counts.max() / counts.min()), 3),
        "overall_rgb_mean": overall_mean,
        "overall_rgb_std": overall_std,
        "imagenet_rgb_mean": list(IMAGENET_MEAN),
        "imagenet_rgb_std": list(IMAGENET_STD),
    }
    return summary, rgb_df


def plot_class_distribution(df: pd.DataFrame, path: Path) -> Path:
    """Save a bar chart of sample counts and percentages per land-cover class."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar(counts.index, counts.values, color="#2b6cb0", edgecolor="white")
    ax.set_title("EuroSAT RGB — Class Distribution (27,000 Sentinel-2 Patches)")
    ax.set_ylabel("Number of images")
    ax.set_ylim(0, counts.max() * 1.16)
    plt.xticks(rotation=30, ha="right")
    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / len(df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 45,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sample_grid(df: pd.DataFrame, path: Path, samples_per_class: int = 5, seed: int = 42) -> Path:
    """Save a 10 x 5 grid showing representative images from each EuroSAT class."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    classes = sorted(df["label"].unique())
    fig, axes = plt.subplots(
        len(classes),
        samples_per_class,
        figsize=(1.8 * samples_per_class + 1.5, 1.35 * len(classes)),
        squeeze=False,
    )
    for row_axes, label in zip(axes, classes):
        subset = df.loc[df["label"] == label, "path"].sample(
            min(samples_per_class, int((df["label"] == label).sum())),
            random_state=seed,
        )
        for ax, img_path in zip(row_axes, subset):
            with Image.open(img_path) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        row_axes[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, labelpad=8)
    fig.suptitle("EuroSAT RGB — Stratified Samples per Land-Cover Class (64x64)", fontsize=11, y=1.005)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rgb_channels(rgb_df: pd.DataFrame, path: Path) -> Path:
    """Plot per-class mean RGB reflectance against ImageNet normalization means."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(rgb_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.bar(x - width, rgb_df["r_mean"], width, label="Red mean", color="#e53e3e")
    ax.bar(x, rgb_df["g_mean"], width, label="Green mean", color="#38a169")
    ax.bar(x + width, rgb_df["b_mean"], width, label="Blue mean", color="#3182ce")

    ax.axhline(IMAGENET_MEAN[0], color="#e53e3e", linestyle="--", linewidth=1, alpha=0.7, label="ImageNet R/G/B mean")
    ax.axhline(IMAGENET_MEAN[1], color="#38a169", linestyle="--", linewidth=1, alpha=0.7)
    ax.axhline(IMAGENET_MEAN[2], color="#3182ce", linestyle="--", linewidth=1, alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(rgb_df["label"], rotation=30, ha="right")
    ax.set_ylabel("Mean pixel intensity [0, 1]")
    ax.set_ylim(0, 0.7)
    ax.set_title("Per-Class RGB Mean Intensity vs. ImageNet Pretraining Statistics")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_eda(
    df: pd.DataFrame,
    figures_dir: Path = ROOT / "reports" / "figures",
    results_dir: Path = ROOT / "reports" / "results",
    seed: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Run complete Task 3 EDA and export summary JSON, per-class CSV, and figures."""
    figures_dir = Path(figures_dir)
    results_dir = Path(results_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary, rgb_df = audit_dataset(df, seed=seed)
    plot_class_distribution(df, figures_dir / "image_eda_classes.png")
    plot_sample_grid(df, figures_dir / "image_eda_samples.png", seed=seed)
    plot_rgb_channels(rgb_df, figures_dir / "image_eda_rgb_channels.png")

    (results_dir / "image_eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rgb_df.to_csv(results_dir / "image_eda_rgb_stats.csv", index=False)
    return summary, rgb_df
