"""T1 orchestration using the team's shared config grid and runner."""

import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from modules.common import ROOT
from modules.common.config import expand_grid, load_config
from modules.common.plots import plot_comparison
from modules.common.metrics import evaluate
from .runner import run_grid
from .eda import run_eda
from .pipeline import build_pipeline, export_features, load_data


def run_experiments(cfg, out_dir=ROOT / "reports", n_jobs=1, ablations=True):
    out_dir = Path(out_dir)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        audit = run_eda(cfg, out_dir)
        splits = load_data(cfg)
        X_train, X_test, y_train, y_test = splits
        majority = int(y_train.mode().iloc[0])
        pd.DataFrame([{"model": "training-majority baseline",
                       **evaluate(y_test, np.full(len(y_test), majority))}]).to_csv(
                           out_dir / "results" / "tabular_baseline.csv", index=False)

        def fixed_data(_):
            return splits

        traditional = run_grid("tabular", cfg, fixed_data, build_pipeline, out_dir, n_jobs)
        # Test columns never take part in model/config selection.
        winner = traditional.loc[traditional.cv_f1_macro.idxmax()]
        selected = list(expand_grid(cfg))[int(winner.config_id) - 1][1]
        selected = copy.deepcopy(selected)
        params = json.loads(winner.best_params)
        selected["model"]["params"] = {k.removeprefix("model__"): [v] for k, v in params.items()}
        (out_dir / "results" / "tabular_selected_config.json").write_text(
            json.dumps(selected, indent=2), encoding="utf-8")

        mlp_cfg = copy.deepcopy(selected)
        # Same training/test rows and train-CV-selected representation as winner.
        mlp_cfg["model"] = {"type": "mlp", "params": {"alpha": [0.0001, 0.01]}}
        mlp = run_grid("tabular_mlp", mlp_cfg, fixed_data, build_pipeline, out_dir, n_jobs)
        comparison = pd.DataFrame([
            {"family": "traditional", **winner.to_dict()},
            {"family": "mlp", **mlp.iloc[0].to_dict()},
        ])
        comparison.to_csv(out_dir / "results" / "tabular_comparison.csv", index=False)
        comparison.to_csv(out_dir / "results" / "tabular_dl.csv", index=False)

        if ablations:
            ablation_cfg = copy.deepcopy(selected)
            ablation_cfg["grid"] = {"preprocessing.unknown": ["impute", "category"],
                                    "model.class_weight": [None, "balanced"]}
            run_grid("tabular_ablation", ablation_cfg, fixed_data, build_pipeline, out_dir, n_jobs)

        fitted = build_pipeline(selected).set_params(**params).fit(X_train, y_train)
        export_features(fitted, splits, out_dir.parent / "features" / "tabular", selected)
        fig = plot_comparison(traditional, top=18)
        fig.savefig(out_dir / "figures" / "tabular_cv_comparison.png", dpi=140)
        plt.close(fig)
        metadata = {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "sklearn": sklearn.__version__,
                    "elapsed_s": time.perf_counter() - start, "n_jobs": n_jobs,
                    "selected_config_id": int(winner.config_id), "audit": audit,
                    "config": cfg, "validation_environment": "Google Colab" if "google.colab" in sys.modules else "local"}
        (out_dir / "results" / "tabular_run.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8")
    return traditional, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "tabular.yaml"))
    parser.add_argument("--data", help="Local bank-additional-full.csv; otherwise download UCI")
    parser.add_argument("--train-size", type=int, help="Stratified train-only subsample")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--no-ablations", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["path"] = str(Path(args.data).resolve())
    if args.train_size:
        cfg["subsample"] = args.train_size
    run_experiments(cfg, args.out_dir, args.n_jobs, not args.no_ablations)


if __name__ == "__main__":
    main()
