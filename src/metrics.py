"""Evaluation metric helpers shared across all approaches."""

from typing import Dict, Iterable, List

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def compute_binary_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> Dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, and Confusion Matrix counts."""
    yt = list(y_true)
    yp = list(y_pred)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
