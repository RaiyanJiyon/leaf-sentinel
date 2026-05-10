"""
evaluation/statistical_analysis.py
------------------------------------
Statistical significance tests for comparing FL methods.

All tests operate on per-sample binary correctness arrays (1=correct, 0=wrong)
so they directly measure classification performance differences.

References:
    - Dietterich (1998): https://doi.org/10.1162/089976698300017197
    - McNemar (1947): comparing classifiers on the same test set
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def _to_correct_array(
    predictions: list[int], targets: list[int]
) -> np.ndarray:
    """Convert (predictions, targets) to a binary correctness array."""
    p = np.asarray(predictions, dtype=int)
    t = np.asarray(targets, dtype=int)
    return (p == t).astype(int)


def compute_confidence_interval(
    scores: list[float],
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute a bootstrap or t-distribution confidence interval for the mean.

    Uses the t-distribution (appropriate for small samples). For large
    samples (n ≥ 30) this is essentially equivalent to the normal CI.

    Args:
        scores:     List of scalar scores (e.g. per-round accuracies).
        confidence: Confidence level in (0, 1).

    Returns:
        (lower, upper) bounds of the confidence interval.
    """
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n < 2:
        mean = float(arr.mean()) if n == 1 else 0.0
        return mean, mean

    se = stats.sem(arr)
    interval = stats.t.interval(confidence, df=n - 1, loc=arr.mean(), scale=se)
    return float(interval[0]), float(interval[1])


def paired_t_test(
    preds_a: list[int],
    preds_b: list[int],
    targets: list[int],
) -> tuple[float, float]:
    """Paired t-test on per-sample correctness of two classifiers.

    Tests H0: mean(correct_a) == mean(correct_b) on the same test set.

    Args:
        preds_a: Predictions from method A.
        preds_b: Predictions from method B.
        targets: Ground-truth labels (same test set).

    Returns:
        (t_statistic, p_value) two-sided.
    """
    if len(preds_a) != len(preds_b) or len(preds_a) != len(targets):
        raise ValueError(
            "preds_a, preds_b, and targets must all have the same length."
        )
    correct_a = _to_correct_array(preds_a, targets).astype(float)
    correct_b = _to_correct_array(preds_b, targets).astype(float)
    t_stat, p_val = stats.ttest_rel(correct_a, correct_b)
    return float(t_stat), float(p_val)


def mcnemar_test(
    preds_a: list[int],
    preds_b: list[int],
    targets: list[int],
) -> tuple[float, float]:
    """McNemar's test comparing two classifiers on the same test set.

    Tests whether the two classifiers make the same kinds of errors.
    More appropriate than the paired t-test for binary correctness data
    (see Dietterich 1998).

    Contingency table:
        b00 = both wrong
        b01 = A wrong, B correct
        b10 = A correct, B wrong
        b11 = both correct

    Uses exact binomial test when b01 + b10 ≤ 25, otherwise chi-square.

    Args:
        preds_a: Predictions from method A.
        preds_b: Predictions from method B.
        targets: Ground-truth labels (same test set).

    Returns:
        (statistic, p_value) two-sided.
    """
    if len(preds_a) != len(preds_b) or len(preds_a) != len(targets):
        raise ValueError(
            "preds_a, preds_b, and targets must all have the same length."
        )
    correct_a = _to_correct_array(preds_a, targets)
    correct_b = _to_correct_array(preds_b, targets)

    # Build 2×2 contingency table
    b11 = int(np.sum((correct_a == 1) & (correct_b == 1)))
    b10 = int(np.sum((correct_a == 1) & (correct_b == 0)))
    b01 = int(np.sum((correct_a == 0) & (correct_b == 1)))
    b00 = int(np.sum((correct_a == 0) & (correct_b == 0)))

    table = np.array([[b11, b10], [b01, b00]])

    exact = (b01 + b10) <= 25
    result = mcnemar(table, exact=exact, correction=True)

    return float(result.statistic), float(result.pvalue)


def compare_methods(
    predictions_files: dict[str, str | Path],
    targets: list[int],
    domain: str = "target",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Pairwise statistical comparison of multiple methods.

    For each pair (A, B) runs both paired t-test and McNemar's test on
    the per-sample correctness arrays loaded from predictions JSON files.

    Args:
        predictions_files: Dict mapping method_name → path to predictions.json
                           (as saved by CrossDomainEvaluator.evaluate_model).
        targets:           Ground-truth labels for the test set.
        domain:            'source' or 'target' — which domain predictions to use.
        alpha:             Significance level for the 'significant' column.

    Returns:
        DataFrame with columns:
            method_a, method_b, t_statistic, t_pvalue, t_significant,
            mcnemar_statistic, mcnemar_pvalue, mcnemar_significant
    """
    method_names = list(predictions_files.keys())
    preds_map: dict[str, list[int]] = {}

    for name, path in predictions_files.items():
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"predictions.json not found: {path}")
        with open(path) as f:
            data = json.load(f)
        key = f"{domain}_predictions"
        if key not in data:
            raise KeyError(f"Key '{key}' not found in {path}")
        preds_map[name] = data[key]

    rows: list[dict] = []
    for i, name_a in enumerate(method_names):
        for name_b in method_names[i + 1:]:
            preds_a = preds_map[name_a]
            preds_b = preds_map[name_b]

            t_stat, t_pval = paired_t_test(preds_a, preds_b, targets)
            mn_stat, mn_pval = mcnemar_test(preds_a, preds_b, targets)

            rows.append({
                "method_a":             name_a,
                "method_b":             name_b,
                "t_statistic":          round(t_stat, 4),
                "t_pvalue":             round(t_pval, 6),
                "t_significant":        t_pval < alpha,
                "mcnemar_statistic":    round(mn_stat, 4),
                "mcnemar_pvalue":       round(mn_pval, 6),
                "mcnemar_significant":  mn_pval < alpha,
            })
            logger.info(
                "%s vs %s | t-test p=%.4f (%s) | McNemar p=%.4f (%s)",
                name_a, name_b,
                t_pval, "sig" if t_pval < alpha else "ns",
                mn_pval, "sig" if mn_pval < alpha else "ns",
            )

    return pd.DataFrame(rows)


def load_and_compare_from_eval_dirs(
    eval_dirs: dict[str, str | Path],
    domain: str = "target",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Convenience wrapper: load predictions.json from multiple eval output dirs.

    Args:
        eval_dirs: Dict mapping method_name → eval output directory
                   (directory containing predictions.json).
        domain:    'source' or 'target'.
        alpha:     Significance level.

    Returns:
        DataFrame from compare_methods.
    """
    # Load targets from the first directory (all must share the same test set)
    first_name = next(iter(eval_dirs))
    first_path = Path(eval_dirs[first_name]) / "predictions.json"
    with open(first_path) as f:
        data = json.load(f)
    targets = data[f"{domain}_targets"]

    predictions_files = {
        name: Path(d) / "predictions.json"
        for name, d in eval_dirs.items()
    }

    return compare_methods(predictions_files, targets, domain=domain, alpha=alpha)
