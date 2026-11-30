"""Training-only EDA plus a raw structural audit (no test label analysis)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .pipeline import NUMERIC, CATEGORICAL, read_raw, load_data


def run_eda(cfg, out_dir):
    out_dir = Path(out_dir)
    figures = out_dir / "figures"
    results = out_dir / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    raw = read_raw(cfg)
    X, X_test, y, y_test = load_data(cfg)
    usable = raw.drop(columns="duration")
    conflicts = usable.groupby(NUMERIC + CATEGORICAL, dropna=False).y.transform("nunique").gt(1)
    audit = {"raw_rows": len(raw), "raw_columns": len(raw.columns),
             "exact_duplicates": int(raw.duplicated().sum()),
             "duplicates_without_duration": int(usable.duplicated().sum()),
             "duplicate_predictor_vectors": int(raw[NUMERIC + CATEGORICAL].duplicated().sum()),
             "conflicting_predictor_rows_retained": int(conflicts.sum()),
             "unknown_rows": int(raw[CATEGORICAL].eq("unknown").any(axis=1).sum()),
             "pdays_999": int(raw.pdays.eq(999).sum()),
             "train_rows": len(X), "test_rows": len(X_test),
             "train_positive_share": float(y.mean())}
    (results / "tabular_data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    missing = pd.DataFrame({"NaN": X.isna().sum(), "unknown": X.eq("unknown").sum()})
    missing.to_csv(results / "tabular_missing.csv")
    X[NUMERIC].describe().T.to_csv(results / "tabular_numeric_summary.csv")
    q1, q3 = X[NUMERIC].quantile(.25), X[NUMERIC].quantile(.75)
    ((X[NUMERIC] < q1 - 1.5 * (q3 - q1)) | (X[NUMERIC] > q3 + 1.5 * (q3 - q1))).mean().to_csv(
        results / "tabular_outliers.csv", header=["iqr_outlier_share"])

    def save(name):
        plt.tight_layout()
        plt.savefig(figures / f"tabular_eda_{name}.png", dpi=140)
        plt.close()

    y.map({0: "no", 1: "yes"}).value_counts().plot.bar(title="Training target distribution")
    save("classes")
    missing.loc[missing.sum(axis=1) > 0].plot.bar(title="Training missing values")
    save("missing")
    numeric = X[NUMERIC].copy()
    numeric.loc[numeric.pdays.eq(999), "pdays"] = float("nan")
    numeric.hist(bins=35, figsize=(12, 9))
    save("numeric")
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(numeric.corr(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NUMERIC)), NUMERIC, rotation=90)
    ax.set_yticks(range(len(NUMERIC)), NUMERIC)
    fig.colorbar(im, ax=ax)
    save("correlation")
    fig, axes = plt.subplots(5, 2, figsize=(14, 18))
    for col, ax in zip(CATEGORICAL, axes.flat):
        X[col].value_counts(dropna=False).plot.barh(ax=ax, title=col)
    save("categories")
    return audit
