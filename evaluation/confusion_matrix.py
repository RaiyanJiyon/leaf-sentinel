"""
evaluation/confusion_matrix.py
-------------------------------
Confusion matrix computation, plotting, and analysis helpers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # headless backend for server environments
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def compute_confusion_matrix(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
) -> np.ndarray:
    """Compute an (num_classes × num_classes) confusion matrix.

    Rows = true class, Columns = predicted class (scikit-learn convention).

    Args:
        predictions: List of predicted class indices.
        targets:     List of ground-truth class indices.
        num_classes: Total number of classes.

    Returns:
        Integer ndarray of shape (num_classes, num_classes).
    """
    labels = list(range(num_classes))
    return confusion_matrix(targets, predictions, labels=labels)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (20, 16),
    normalize: bool = True,
    cmap: str = "Blues",
) -> None:
    """Save a seaborn heatmap of the confusion matrix as a PNG.

    When the number of classes is large (> 15) the axis tick labels are
    omitted for readability unless explicitly requested.

    Args:
        cm:          Confusion matrix from compute_confusion_matrix().
        class_names: List of class name strings.
        output_path: File path to write the PNG.
        title:       Plot title.
        figsize:     Matplotlib figure size in inches.
        normalize:   If True, normalise each row (true class) to [0, 1].
        cmap:        Seaborn/Matplotlib colormap name.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        # Avoid divide-by-zero for classes with no ground-truth samples
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_plot = cm.astype(float) / row_sums
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
    else:
        cm_plot = cm
        fmt = "d"
        vmin, vmax = None, None

    num_classes = len(class_names)
    show_annot = num_classes <= 15

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_plot,
        annot=show_annot,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names if num_classes <= 36 else False,
        yticklabels=class_names if num_classes <= 36 else False,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.4 if num_classes <= 20 else 0,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=14, pad=14)

    if num_classes <= 36:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", output_path)


def get_most_confused_pairs(
    cm: np.ndarray,
    class_names: list[str],
    top_k: int = 10,
) -> list[tuple[str, str, int]]:
    """Return the top-k most confused (true, predicted) class pairs.

    Off-diagonal entries are ranked by count (descending).

    Args:
        cm:          Confusion matrix (num_classes × num_classes).
        class_names: List of class name strings.
        top_k:       Number of pairs to return.

    Returns:
        List of (true_class, predicted_class, count) tuples.
    """
    num_classes = cm.shape[0]
    pairs: list[tuple[int, int, int]] = []

    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((i, j, int(cm[i, j])))

    pairs.sort(key=lambda x: x[2], reverse=True)

    return [
        (class_names[i], class_names[j], count)
        for i, j, count in pairs[:top_k]
    ]


def save_confusion_matrix_report(
    cm: np.ndarray,
    class_names: list[str],
    output_dir: Path,
    prefix: str = "",
    title: str = "Confusion Matrix",
    figsize: tuple[int, int] = (20, 16),
) -> dict:
    """Save both the PNG heatmap and a JSON summary of confused pairs.

    Args:
        cm:          Confusion matrix.
        class_names: List of class name strings.
        output_dir:  Directory to write outputs.
        prefix:      Optional filename prefix (e.g. "source_" or "target_").
        title:       Plot title.
        figsize:     Figure size for the heatmap.

    Returns:
        Dict with keys 'most_confused_pairs' (list) and 'plot_path' (str).
    """
    import json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / f"{prefix}confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, png_path, title=title, figsize=figsize)

    confused_pairs = get_most_confused_pairs(cm, class_names, top_k=20)
    pairs_serialisable = [
        {"true": t, "predicted": p, "count": c} for t, p, c in confused_pairs
    ]

    report = {
        "most_confused_pairs": pairs_serialisable,
        "plot_path": str(png_path),
        "total_samples": int(cm.sum()),
        "num_classes": cm.shape[0],
    }

    with open(output_dir / f"{prefix}confusion_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report
