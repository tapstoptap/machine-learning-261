"""Run a grid of experiments and write one results row per config.

A task provides two functions:
    load_data(cfg)      -> X_train, X_test, y_train, y_test
    build_pipeline(cfg) -> an unfitted sklearn Pipeline

Config keys read here (everything else belongs to the task):
    seed          random seed (default 42)
    cv            number of CV folds (default 5)
    model.params  optional hyperparameter grid, searched by CV on the training
                  set only. The classifier step must be named "model".

Pick the best config by cv_f1_macro. The test columns are for reporting only.
"""

import json
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from . import ROOT
from .config import expand_grid
from .metrics import evaluate
from .plots import save_confusion_matrix


def split(X, y, seed=42, test_size=0.2):
    """The single stratified train/test split. Call it from load_data."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def run_grid(task, cfg, load_data, build_pipeline, out_dir=ROOT / "reports", n_jobs=-1):
    results_path = out_dir / "results" / f"{task}.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for config_id, (choices, exp) in enumerate(expand_grid(cfg), start=1):
        X_train, X_test, y_train, y_test = load_data(exp)
        params = (exp.get("model") or {}).get("params") or {}
        search = GridSearchCV(
            build_pipeline(exp),
            {
                f"model__{name}": value if isinstance(value, list) else [value]
                for name, value in params.items()
            },
            cv=StratifiedKFold(exp.get("cv", 5), shuffle=True, random_state=exp.get("seed", 42)),
            scoring="f1_macro",
            n_jobs=n_jobs,
            error_score="raise",
        )
        start = time.perf_counter()
        search.fit(X_train, y_train)
        search_time = time.perf_counter() - start
        y_pred = search.predict(X_test)

        row = {"config_id": config_id}
        row.update({key: json.dumps(value) for key, value in choices.items()})
        row.update(
            best_params=json.dumps(search.best_params_),
            cv_f1_macro=search.best_score_,
            **evaluate(y_test, y_pred),
            train_time_s=search.refit_time_,
            search_time_s=search_time,
        )
        rows.append(row)
        # Rewritten after every config so a disconnected runtime keeps its results.
        pd.DataFrame(rows).to_csv(results_path, index=False)
        save_confusion_matrix(
            y_test,
            y_pred,
            out_dir / "figures" / f"{task}_cm_{config_id:02d}.png",
            title=f"{task} config {config_id}",
        )
        print(f"[{task}] config {config_id}: cv_f1_macro={search.best_score_:.4f} "
              f"({search_time:.1f}s) {choices}")
    return pd.DataFrame(rows)
