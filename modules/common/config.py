"""Load YAML configs and expand them into an experiment grid."""

import copy
import itertools

import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _set_dotted(cfg, key, value):
    *parents, leaf = key.split(".")
    for part in parents:
        cfg = cfg.setdefault(part, {})
    cfg[leaf] = value


def expand_grid(cfg):
    """Yield (choices, config) for every combination in cfg["grid"].

    "grid" maps a dotted key to a list of options, e.g.
        grid:
          scaler: [{type: standard}, {type: minmax, feature_range: [0, 1]}]
          pca.variance: [null, 0.90, 0.95]
    Each option replaces the value at that key. Without "grid", the config
    itself is the only experiment.
    """
    base = {k: v for k, v in cfg.items() if k != "grid"}
    grid = cfg.get("grid") or {}
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        choices = dict(zip(keys, values))
        out = copy.deepcopy(base)
        for key, value in choices.items():
            _set_dotted(out, key, copy.deepcopy(value))
        yield choices, out
