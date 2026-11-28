"""Regression checks for T1 split integrity and fitted preprocessing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from modules.common import ROOT
from modules.common.config import expand_grid, load_config
from modules.tabular.pipeline import (BankCleaner, CATEGORICAL, NUMERIC,
                                      build_pipeline, export_features, load_data,
                                      predictor_groups)


class TabularTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        frame = pd.DataFrame({col: np.arange(100, dtype=float) for col in NUMERIC})
        for col in CATEGORICAL:
            frame[col] = ["no" if i % 3 else "unknown" for i in range(100)]
        frame["duration"] = np.arange(100)
        frame["y"] = ["yes" if i % 4 == 0 else "no" for i in range(100)]
        # A predictor-duplicate with a different duration must still be removed.
        duplicate = frame.iloc[[1]].copy()
        duplicate["duration"] = 1000
        frame = pd.concat([frame, duplicate], ignore_index=True)
        path = Path(self.temp.name) / "bank.csv"
        frame.to_csv(path, sep=";", index=False)
        self.cfg = load_config(ROOT / "configs" / "tabular.yaml")
        self.cfg["data"]["path"] = str(path)

    def test_grid_and_split(self):
        self.assertEqual(len(list(expand_grid(self.cfg))), 18)
        a = load_data(self.cfg)
        b = load_data(self.cfg)
        self.assertEqual(len(a[0]) + len(a[1]), 101)
        self.assertFalse(set(a[0].index) & set(a[1].index))
        self.assertFalse(set(map(tuple, a[0].to_numpy())) & set(map(tuple, a[1].to_numpy())))
        self.assertNotIn("duration", a[0])
        groups = predictor_groups(a[0])
        for train_ids, val_ids in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(a[0], a[2], groups):
            self.assertFalse(set(groups[train_ids]) & set(groups[val_ids]))
        pd.testing.assert_frame_equal(a[0], b[0])
        self.cfg["subsample"] = 40
        self.cfg["data"]["train_size"] = 10  # canonical key takes precedence
        sampled = load_data(self.cfg)
        self.assertEqual(len(sampled[0]), 40)
        pd.testing.assert_frame_equal(a[1], sampled[1])
        self.cfg["subsample"] = None
        self.assertEqual(len(load_data(self.cfg)[0]), len(a[0]))
        self.cfg.pop("subsample")
        self.assertEqual(len(load_data(self.cfg)[0]), 10)  # old config compatibility

    def test_domain_rules_and_unknown_modes(self):
        X = load_data(self.cfg)[0].copy()
        X.loc[X.index[0], "pdays"] = 999
        imputed = BankCleaner().fit_transform(X)
        self.assertEqual(imputed.iloc[0].pdays, 0)
        self.assertEqual(imputed.iloc[0].previously_contacted, 0)
        self.assertTrue(imputed[CATEGORICAL].isna().any().any())
        category = BankCleaner(unknown="category").fit_transform(X)
        self.assertTrue(category[CATEGORICAL].eq("unknown").any().any())

    def test_test_values_do_not_fit_imputer(self):
        X_train, X_test, y_train, _ = load_data(self.cfg)
        X_train = X_train.copy()
        X_train.loc[X_train.index[:4], "age"] = np.nan
        pipeline = build_pipeline(self.cfg)
        pipeline.fit(X_train, y_train)
        stats = pipeline["preprocess"].named_transformers_["numeric"]["imputer"].statistics_.copy()
        X_test = X_test.copy()
        X_test["age"] = 1e9
        X_test["job"] = "new-unseen-category"
        features = pipeline[:-1].transform(X_test)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(stats[0], X_train.age.median())
        np.testing.assert_array_equal(stats, pipeline["preprocess"].named_transformers_["numeric"]["imputer"].statistics_)

    def test_all_model_types_pca_and_export(self):
        splits = load_data(self.cfg)
        for kind in ["lr", "svm", "rf", "mlp"]:
            cfg = dict(self.cfg, model={"type": kind}, pca={"variance": .9})
            pipeline = clone(build_pipeline(cfg)).fit(splits[0], splits[2])
            self.assertEqual(len(pipeline.predict(splits[1])), len(splits[1]))
            self.assertGreaterEqual(pipeline["pca"].explained_variance_ratio_.sum(), .9)
        directory = Path(self.temp.name) / "features"
        manifest = export_features(pipeline, splits, directory, cfg)
        self.assertEqual(len(manifest["files"]), 6)
        np.testing.assert_allclose(np.load(directory / "X_test.npy"),
                                   pipeline[:-1].transform(splits[1]), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
