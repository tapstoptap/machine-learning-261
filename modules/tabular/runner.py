"""T1 adapter of the common runner: group identical predictors in every CV fold.

Output names, metrics, model step and config expansion match common.runner.
No changes to the shared modules used by T2/T3 are needed.
"""

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from modules.common.config import expand_grid
from modules.common.metrics import evaluate
from modules.common.plots import save_confusion_matrix
from .pipeline import predictor_groups


def run_grid(task, cfg, load_data, build_pipeline, out_dir, n_jobs=1):
    out_dir = Path(out_dir)
    results_path = out_dir / "results" / f"{task}.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for config_id, (choices, exp) in enumerate(expand_grid(cfg), start=1):
        X_train, X_test, y_train, y_test = load_data(exp)
        params = exp["model"].get("params") or {}
        search = GridSearchCV(
            build_pipeline(exp),
            {f"model__{name}": value if isinstance(value, list) else [value]
             for name, value in params.items()},
            cv=StratifiedGroupKFold(n_splits=exp.get("cv", 5), shuffle=True,
                                    random_state=exp.get("seed", 42)),
            scoring="f1_macro", n_jobs=n_jobs, error_score="raise")
        start = time.perf_counter()
        search.fit(X_train, y_train, groups=predictor_groups(X_train))
        elapsed = time.perf_counter() - start
        predicted = search.predict(X_test)
        row = {"config_id": config_id,
               **{key: json.dumps(value) for key, value in choices.items()},
               "best_params": json.dumps(search.best_params_),
               "cv_f1_macro": search.best_score_,
               "cv_f1_macro_std": search.cv_results_["std_test_score"][search.best_index_],
               **evaluate(y_test, predicted), "train_time_s": search.refit_time_,
               "search_time_s": elapsed}
        rows.append(row)
        pd.DataFrame(rows).to_csv(results_path, index=False)
        # Persist every candidate/fold score, including settings not selected.
        pd.DataFrame(search.cv_results_).to_csv(
            out_dir / "results" / f"{task}_cv_{config_id:02d}.csv", index=False)
        save_confusion_matrix(y_test, predicted,
                              out_dir / "figures" / f"{task}_cm_{config_id:02d}.png",
                              title=f"{task} config {config_id}; 0=no, 1=yes")
        print(f"[{task}] {config_id}: CV macro F1={search.best_score_:.4f} ({elapsed:.1f}s)", flush=True)
    return pd.DataFrame(rows)
