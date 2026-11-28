"""T2 text classification data loading and cleaning utilities."""

from modules.text.cleaning import clean_records, clean_text
from modules.text.data import (
    AG_NEWS_FILENAMES,
    AG_NEWS_URLS,
    LABEL_NAMES,
    file_sha256,
    load_ag_news,
    to_xy,
)

__all__ = [
    "AG_NEWS_FILENAMES",
    "AG_NEWS_URLS",
    "LABEL_NAMES",
    "clean_records",
    "clean_text",
    "file_sha256",
    "load_ag_news",
    "to_xy",
]
