"""Controlled ablations, paradigm comparison plots, and qualitative error analysis for Task 3."""

from __future__ import annotations

import copy
import json
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from modules.common import ROOT
from modules.common.metrics import evaluate
from modules.common.plots import save_confusion_matrix
from modules.image.data import get_splits
from modules.image.features import MANIFEST_PATH
from modules.image.pipeline import build_pipeline, load_data


def _deep_merge(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def run_ablation_suite(
    ablation_cfg: dict,
    out_dir: Path = ROOT / "reports",
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Run targeted Task 3 ablations with per-fold transformer caching for fast PCA/Scaler reuse."""
    out_dir = Path(out_dir)
    results_path = out_dir / "results" / "image_ablation.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    base = {k: v for k, v in ablation_cfg.items() if k != "experiments"}
    specs = ablation_cfg.get("experiments") or []
    rows = []

    for idx, spec in enumerate(specs, start=1):
        exp = _deep_merge(base, spec.get("overrides") or {})
        group = spec.get("group", "ablation")
        name = spec.get("name", f"ablation_{idx:02d}")

        X_train, X_test, y_train, y_test = load_data(exp)
        params = (exp.get("model") or {}).get("params") or {}

        with tempfile.TemporaryDirectory() as cache_dir:
            pipe = build_pipeline(exp)
            if (exp.get("pca") or {}).get("variance") is not None:
                pipe.memory = cache_dir
            search = GridSearchCV(
                pipe,
                {
                    f"model__{k}": v if isinstance(v, list) else [v]
                    for k, v in params.items()
                },
                cv=StratifiedKFold(exp.get("cv", 5), shuffle=True, random_state=exp.get("seed", 42)),
                scoring="f1_macro",
                n_jobs=n_jobs,
                error_score="raise",
            )
            t0 = time.perf_counter()
            search.fit(X_train, y_train)
            search_time = time.perf_counter() - t0
            y_pred = search.predict(X_test)
            pca_step = search.best_estimator_.named_steps.get("pca")
            pca_components = (
                int(pca_step.n_components_)
                if hasattr(pca_step, "n_components_")
                else int(X_train.shape[1])
            )

        fcfg = exp.get("feature") or {}
        backbone = fcfg.get("backbone", "resnet50")
        resize = int(fcfg.get("resize", 64 if backbone == "hog" else 224))

        row = {
            "ablation_id": idx,
            "group": group,
            "name": name,
            "backbone": backbone,
            "resize": resize,
            "input_dim": int(X_train.shape[1]),
            "pca_components": pca_components,
            "scaler": json.dumps(exp.get("scaler")),
            "pca_variance": (exp.get("pca") or {}).get("variance"),
            "classifier": (exp.get("model") or {}).get("type", "lr").upper(),
            "best_params": json.dumps(search.best_params_),
            "cv_f1_macro": search.best_score_,
            **evaluate(y_test, y_pred),
            "train_time_s": search.refit_time_,
            "search_time_s": search_time,
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(results_path, index=False)
        save_confusion_matrix(
            y_test,
            y_pred,
            out_dir / "figures" / f"image_ablation_cm_{idx:02d}.png",
            title=f"Ablation {idx}: {name}",
        )
        print(
            f"[image_ablation] {idx:02d}/{len(specs)} ({name}): "
            f"cv_f1_macro={search.best_score_:.4f}, test_f1={row['f1_macro']:.4f}, "
            f"dims={X_train.shape[1]}->{pca_components} ({search_time:.1f}s)",
            flush=True,
        )
    return pd.DataFrame(rows)


def plot_full_comparisons(
    main_results: pd.DataFrame,
    ablation_results: pd.DataFrame,
    figures_dir: Path = ROOT / "reports" / "figures",
) -> Path:
    """Save a 3-panel summary chart covering Backbones, Resize Sensitivity, and Scaler/PCA/RBF-SVM."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    ranked_main = main_results.copy()
    ranked_main["backbone"] = ranked_main["feature.backbone"].apply(json.loads)
    ranked_main["classifier"] = ranked_main["model"].apply(lambda s: json.loads(s)["type"].upper())

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("files", {}) if MANIFEST_PATH.exists() else {}

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # Panel 1: Traditional HOG vs CNNs vs Vision Transformer (Best CV per representation)
    best_per_rep = []
    hog_rows = ablation_results[ablation_results["backbone"] == "hog"]
    if not hog_rows.empty:
        top_hog = hog_rows.sort_values("cv_f1_macro", ascending=False).iloc[0]
        best_per_rep.append(("HOG (64x64)\nTraditional", top_hog["cv_f1_macro"], top_hog["f1_macro"], "#718096"))
    palette = {"resnet50": "#2b6cb0", "efficientnet_b0": "#2f855a", "vit_b_16": "#b7791f"}
    labels_pretty = {
        "resnet50": "ResNet-50\n(CNN 2048-d)",
        "efficientnet_b0": "EfficientNet-B0\n(CNN 1280-d)",
        "vit_b_16": "ViT-B/16\n(ViT 768-d)",
    }
    for b in ("resnet50", "efficientnet_b0", "vit_b_16"):
        sub = ranked_main[ranked_main["backbone"] == b]
        if not sub.empty:
            top = sub.sort_values("cv_f1_macro", ascending=False).iloc[0]
            best_per_rep.append((labels_pretty.get(b, b), top["cv_f1_macro"], top["f1_macro"], palette.get(b, "#3182ce")))

    rep_df = pd.DataFrame(best_per_rep, columns=["rep", "cv", "test", "color"])
    x0 = np.arange(len(rep_df))
    axes[0].bar(x0 - 0.17, rep_df["cv"], width=0.34, label="5-Fold CV Macro-F1", color=rep_df["color"], alpha=0.82)
    axes[0].bar(x0 + 0.17, rep_df["test"], width=0.34, label="Test Macro-F1", color=rep_df["color"], edgecolor="black", linewidth=0.8)
    for xi, cv_v, te_v in zip(x0, rep_df["cv"], rep_df["test"]):
        axes[0].text(xi + 0.17, te_v + 0.008, f"{te_v:.3f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(rep_df["rep"], fontsize=8.5)
    axes[0].set_ylim(0.50, 1.02)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("(a) Traditional HOG vs. CNNs vs. ViT")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel 2: Spatial Resize Resolution Sensitivity (EfficientNet-B0 + LR)
    resize_rows = ablation_results[ablation_results["group"] == "resize"].copy()
    eff_224 = ranked_main[(ranked_main["backbone"] == "efficientnet_b0") & (ranked_main["classifier"] == "LR")]
    pts = []
    for _, r in resize_rows.iterrows():
        stem_tr = f"efficientnet_b0_r{int(r['resize'])}_imagenet_train.npy"
        ext_t = manifest.get(stem_tr, {}).get("extraction_time_s", np.nan)
        pts.append((int(r["resize"]), r["cv_f1_macro"], r["f1_macro"], ext_t))
    if not eff_224.empty:
        r224 = eff_224.iloc[0]
        ext_t = manifest.get("efficientnet_b0_r224_imagenet_train.npy", {}).get("extraction_time_s", np.nan)
        pts.append((224, r224["cv_f1_macro"], r224["f1_macro"], ext_t))
    pts.sort(key=lambda t: t[0])
    if pts:
        res_x = [f"{p[0]}x{p[0]}" for p in pts]
        axes[1].plot(res_x, [p[1] for p in pts], marker="o", linewidth=2, label="5-Fold CV Macro-F1", color="#2f855a")
        axes[1].plot(res_x, [p[2] for p in pts], marker="s", linewidth=2, linestyle="--", label="Test Macro-F1", color="#2b6cb0")
        for rx, p in zip(res_x, pts):
            note = f"{p[2]:.3f}" + (f"\n({p[3]:.1f}s)" if np.isfinite(p[3]) else "")
            axes[1].annotate(note, (rx, p[2]), textcoords="offset points", xytext=(0, -24), ha="center", fontsize=8)
    axes[1].set_ylim(0.80, 0.99)
    axes[1].set_title("(b) Input Resize Sensitivity (EfficientNet-B0)")
    axes[1].set_ylabel("Macro-F1")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")

    # Panel 3: Scaler, PCA Variance & Nonlinear RBF-SVM Ablation (on ViT-B/16)
    prep_rows = ablation_results[ablation_results["group"] == "preprocessing"].copy()
    prep_backbone = prep_rows["backbone"].iloc[0] if not prep_rows.empty else "vit_b_16"
    base_lr = ranked_main[(ranked_main["backbone"] == prep_backbone) & (ranked_main["classifier"] == "LR")]
    if not base_lr.empty:
        b_row = base_lr.iloc[0]
        prep_plot = pd.concat(
            [
                pd.DataFrame([{"name": "ViT-B/16 + Standard + No PCA + LR", "cv_f1_macro": b_row["cv_f1_macro"]}]),
                prep_rows[["name", "cv_f1_macro"]],
            ],
            ignore_index=True,
        )
    else:
        prep_plot = prep_rows[["name", "cv_f1_macro"]]
    prep_plot = prep_plot.sort_values("cv_f1_macro", ascending=True)
    axes[2].barh(prep_plot["name"], prep_plot["cv_f1_macro"], color="#4a5568")
    axes[2].set_xlim(max(0.88, prep_plot["cv_f1_macro"].min() - 0.012), min(1.0, prep_plot["cv_f1_macro"].max() + 0.008))
    for yi, v in enumerate(prep_plot["cv_f1_macro"]):
        axes[2].text(v + 0.0004, yi, f"{v:.4f}", va="center", fontsize=7.5)
    axes[2].set_xlabel("5-Fold CV Macro-F1")
    axes[2].set_title("(c) Scaling, PCA & RBF-SVM (ViT-B/16)")
    axes[2].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_path = figures_dir / "image_ablation_summary.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_error_analysis(
    cfg: dict,
    best_backbone: str,
    best_model_cfg: dict,
    out_dir: Path = ROOT / "reports",
    max_tiles: int = 10,
) -> tuple[pd.DataFrame, Path]:
    """Fit the CV-selected winner on X_train, tabulate top confused class pairs, and plot failure tiles."""
    out_dir = Path(out_dir)
    exp = copy.deepcopy(cfg)
    exp.setdefault("feature", {})["backbone"] = best_backbone
    exp["model"] = copy.deepcopy(best_model_cfg)

    _, test_df = get_splits(exp)
    X_train, X_test, y_train, y_test = load_data(exp)

    params = (exp.get("model") or {}).get("params") or {}
    search = GridSearchCV(
        build_pipeline(exp),
        {f"model__{k}": v if isinstance(v, list) else [v] for k, v in params.items()},
        cv=StratifiedKFold(exp.get("cv", 5), shuffle=True, random_state=exp.get("seed", 42)),
        scoring="f1_macro",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_
    y_pred = best_pipe.predict(X_test)

    errors_mask = y_pred != y_test
    err_df = pd.DataFrame(
        {
            "path": test_df["path"].to_numpy(),
            "rel_path": test_df["rel_path"].to_numpy(),
            "true_label": y_test,
            "pred_label": y_pred,
        }
    )
    mis_df = err_df.loc[errors_mask].reset_index(drop=True)

    pairs = (
        mis_df.groupby(["true_label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    pairs["share_of_errors"] = (pairs["count"] / max(len(mis_df), 1)).round(4)
    pairs_path = out_dir / "results" / "image_confused_pairs.csv"
    pairs.to_csv(pairs_path, index=False)

    picked_rows = []
    for _, pair_row in pairs.head(max_tiles).iterrows():
        match = mis_df[
            (mis_df["true_label"] == pair_row["true_label"])
            & (mis_df["pred_label"] == pair_row["pred_label"])
        ]
        if not match.empty:
            picked_rows.append(match.iloc[0])
        if len(picked_rows) >= max_tiles:
            break

    ncols = 5
    nrows = max(1, int(np.ceil(len(picked_rows) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 2.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, item in zip(axes.ravel(), picked_rows):
        with Image.open(item["path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"True: {item['true_label']}\nPred: {item['pred_label']}", fontsize=8.5, color="#9b2c2c")
        ax.axis("off")

    fig.suptitle(
        f"Representative Test Misclassifications ({best_backbone} + {exp['model']['type'].upper()} — "
        f"{len(mis_df)}/{len(y_test)} errors, {100.0 * (1 - len(mis_df)/len(y_test)):.2f}% accuracy)",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    fig_path = out_dir / "figures" / "image_error_analysis.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pairs, fig_path


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to reproduce all Task 3 EDA, feature extraction, CV grids, and plots."""
    import argparse

    from modules.common.config import expand_grid, load_config
    from modules.common.plots import plot_comparison
    from modules.common.runner import run_grid
    from modules.image.data import build_dataframe, ensure_eurosat
    from modules.image.eda import run_eda
    from modules.image.features import ensure_split_features

    parser = argparse.ArgumentParser(description="Reproduce Task 3 (EuroSAT RGB) end-to-end pipeline.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "image.yaml"), help="Path to main YAML config.")
    parser.add_argument(
        "--ablation-config",
        default=str(ROOT / "configs" / "image_ablation.yaml"),
        help="Path to ablation YAML config.",
    )
    parser.add_argument("--subsample", type=int, default=None, help="Optional stratified training subsample size.")
    parser.add_argument("--test-subsample", type=int, default=None, help="Optional stratified test subsample size.")
    parser.add_argument("--skip-eda", action="store_true", help="Skip the 27,000-image EDA audit and figures.")
    parser.add_argument("--skip-ablations", action="store_true", help="Run only the main backbone x classifier grid.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    ablation_cfg = load_config(args.ablation_config)
    for c in (cfg, ablation_cfg):
        if args.subsample is not None:
            c["subsample"] = args.subsample
        if args.test_subsample is not None:
            c.setdefault("data", {})["test_subsample"] = args.test_subsample

    class_root = ensure_eurosat(cfg)
    df = build_dataframe(class_root=class_root, cfg=cfg)

    figures_dir = ROOT / "reports" / "figures"
    results_dir = ROOT / "reports" / "results"

    if not args.skip_eda:
        run_eda(df, figures_dir=figures_dir, results_dir=results_dir, seed=int(cfg.get("seed", 42)))

    seen = set()
    for _, exp_cfg in expand_grid(cfg):
        b = exp_cfg["feature"]["backbone"]
        if b not in seen:
            seen.add(b)
            ensure_split_features(exp_cfg)

    task_name = "image" if args.subsample is None else f"image_sub{args.subsample}"
    results = run_grid(task_name, cfg, load_data, build_pipeline)

    ranked = results.copy()
    ranked["backbone"] = ranked["feature.backbone"].apply(json.loads)
    ranked["classifier"] = ranked["model"].apply(lambda s: json.loads(s)["type"].upper())
    ranked["label"] = ranked["backbone"] + " + " + ranked["classifier"]
    ranked = ranked.sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)

    if args.subsample is None:
        fig1 = plot_comparison(ranked, metric="cv_f1_macro", label="label")
        fig1.savefig(figures_dir / "image_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig1)

        pivot_cv = ranked.pivot(index="classifier", columns="backbone", values="cv_f1_macro")
        pivot_test = ranked.pivot(index="classifier", columns="backbone", values="f1_macro")
        fig2, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
        pivot_cv.plot.bar(ax=axes[0], rot=0, title="5-Fold CV Macro-F1 (Train Split)")
        pivot_test.plot.bar(ax=axes[1], rot=0, title="Held-Out Test Macro-F1")
        for ax in axes:
            ax.set_ylim(max(0.0, ranked["cv_f1_macro"].min() - 0.05), 1.0)
            ax.set_ylabel("Macro-F1")
            ax.grid(axis="y", alpha=0.3)
        fig2.suptitle("Backbone Comparison on EuroSAT RGB: ResNet-50 vs. EfficientNet-B0 vs. ViT-B/16", y=1.02)
        fig2.tight_layout()
        fig2.savefig(figures_dir / "image_backbone_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig2)

    if not args.skip_ablations:
        ablation_results = run_ablation_suite(ablation_cfg, out_dir=ROOT / "reports")
        if args.subsample is None:
            plot_full_comparisons(results, ablation_results, figures_dir=figures_dir)

    if args.subsample is None:
        best = ranked.iloc[0]
        run_error_analysis(cfg, best["backbone"], json.loads(best["model"]), out_dir=ROOT / "reports")


if __name__ == "__main__":
    main()
