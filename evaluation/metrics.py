"""
evaluation/metrics.py
---------------------
Core metric computation functions for classification evaluation.
All functions are pure (no side effects) and work on plain Python lists.
"""

from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_accuracy(predictions: list[int], targets: list[int]) -> float:
    """Top-1 accuracy.

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.

    Returns:
        Accuracy in [0, 1].
    """
    if len(predictions) != len(targets):
        raise ValueError(
            f"predictions and targets must have the same length, "
            f"got {len(predictions)} and {len(targets)}"
        )
    return float(accuracy_score(targets, predictions))


def compute_macro_f1(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
) -> float:
    """Macro-averaged F1 score (unweighted mean over all classes).

    Handles class imbalance by averaging per-class F1 without weighting
    by support. Classes with zero predictions and zero support contribute 0.

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.
        num_classes: Total number of classes (used for label range).

    Returns:
        Macro F1 in [0, 1].
    """
    labels = list(range(num_classes))
    return float(
        f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)
    )


def compute_per_class_f1(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
    class_names: list[str],
) -> dict[str, float]:
    """Per-class F1 scores.

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.
        num_classes: Total number of classes.
        class_names: List of class name strings (length == num_classes).

    Returns:
        Dict mapping class_name → F1 score.
    """
    if len(class_names) != num_classes:
        raise ValueError(
            f"class_names length ({len(class_names)}) must equal num_classes ({num_classes})"
        )
    labels = list(range(num_classes))
    per_class = f1_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    return {class_names[i]: float(per_class[i]) for i in range(num_classes)}


def compute_per_class_precision(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
    class_names: list[str],
) -> dict[str, float]:
    """Per-class precision scores.

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.
        num_classes: Total number of classes.
        class_names: List of class name strings.

    Returns:
        Dict mapping class_name → precision score.
    """
    labels = list(range(num_classes))
    per_class = precision_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    return {class_names[i]: float(per_class[i]) for i in range(num_classes)}


def compute_per_class_recall(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
    class_names: list[str],
) -> dict[str, float]:
    """Per-class recall scores.

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.
        num_classes: Total number of classes.
        class_names: List of class name strings.

    Returns:
        Dict mapping class_name → recall score.
    """
    labels = list(range(num_classes))
    per_class = recall_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    return {class_names[i]: float(per_class[i]) for i in range(num_classes)}


def compute_all_metrics(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
    class_names: list[str],
) -> dict:
    """Compute accuracy, macro F1, and per-class F1/precision/recall in one call.

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.
        num_classes: Total number of classes.
        class_names: List of class name strings.

    Returns:
        Dict with keys:
            accuracy         (float)
            macro_f1         (float)
            macro_precision  (float)
            macro_recall     (float)
            per_class_f1     (dict[str, float])
            per_class_precision (dict[str, float])
            per_class_recall    (dict[str, float])
            num_samples      (int)
    """
    labels = list(range(num_classes))

    f1_scores = f1_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    prec_scores = precision_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    rec_scores = recall_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )

    return {
        "accuracy":            float(accuracy_score(targets, predictions)),
        "macro_f1":            float(f1_scores.mean()),
        "macro_precision":     float(prec_scores.mean()),
        "macro_recall":        float(rec_scores.mean()),
        "per_class_f1":        {class_names[i]: float(f1_scores[i])   for i in range(num_classes)},
        "per_class_precision": {class_names[i]: float(prec_scores[i]) for i in range(num_classes)},
        "per_class_recall":    {class_names[i]: float(rec_scores[i])  for i in range(num_classes)},
        "num_samples":         len(targets),
    }
