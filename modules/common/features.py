"""Save and load extracted features."""

import numpy as np

from . import ROOT

FEATURE_DIR = ROOT / "features"


def feature_path(task, name):
    return FEATURE_DIR / task / f"{name}.npy"


def save_features(task, name, array):
    path = feature_path(task, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(array))
    return path


def load_features(task, name):
    return np.load(feature_path(task, name))
