"""Task 3 (Image Classification) modules for EuroSAT RGB."""

from .pipeline import build_pipeline, extract_features, load_data

__all__ = ["load_data", "extract_features", "build_pipeline"]
