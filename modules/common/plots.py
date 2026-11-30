"""Figures shared by all tasks."""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(y_true, y_pred, path, title=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_classes = len(set(y_true) | set(y_pred))
    size = max(4, 0.35 * n_classes)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        ax=ax,
        cmap="Blues",
        colorbar=False,
        xticks_rotation=90 if n_classes > 5 else "horizontal",
        include_values=n_classes <= 15,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_comparison(results, metric="cv_f1_macro", label="config_id", top=15):
    """Horizontal bar chart of the best configs in a results DataFrame."""
    data = results.nlargest(top, metric).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(data) + 1.5))
    ax.barh(data[label].astype(str), data[metric])
    ax.set_xlabel(metric)
    ax.set_ylabel(label)
    fig.tight_layout()
    return fig
