from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score


def compute_classification_metrics(
    y_true: np.ndarray | List[int],
    y_pred: np.ndarray | List[int],
    num_classes: int = 15,
) -> Dict[str, object]:
    """Compute OA, Mean Class Accuracy, Macro F1-score, per-class metrics, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    labels = list(range(num_classes))

    oa = float(accuracy_score(y_t, y_p))
    m_acc = float(balanced_accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    per_class_f1 = [
        float(v)
        for v in f1_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    ]

    cm = confusion_matrix(y_t, y_p, labels=labels)
    row_sums = cm.sum(axis=1)
    per_class_acc = [
        float(cm[i, i] / row_sums[i]) if row_sums[i] > 0 else 0.0
        for i in range(num_classes)
    ]

    return {
        "overall_accuracy": oa,
        "mean_class_accuracy": m_acc,
        "macro_f1": macro_f1,
        "per_class_accuracy": per_class_acc,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }
