"""Expose T2 entry points for the shared notebook template."""

from modules.text.data import load_ag_news, to_xy
from modules.text.embeddings import extract_features
from modules.text.tfidf import build_pipeline


def load_data(cfg):
    """Load the official AG News splits with an optional train subsample."""
    if "subsample" in cfg:
        cfg = {**cfg, "data": {**cfg.get("data", {}), "train_size": cfg["subsample"]}}
    return to_xy(load_ag_news(cfg))


__all__ = ["load_data", "build_pipeline", "extract_features"]
