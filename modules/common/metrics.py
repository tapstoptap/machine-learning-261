"""Evaluation metrics shared by all tasks."""

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def evaluate(y_true, y_pred):
    scores = {"accuracy": accuracy_score(y_true, y_pred)}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=0
        )
        scores[f"precision_{average}"] = precision
        scores[f"recall_{average}"] = recall
        scores[f"f1_{average}"] = f1
    return scores
