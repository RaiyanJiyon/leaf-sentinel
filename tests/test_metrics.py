"""
tests/test_metrics.py
----------------------
Unit tests for evaluation/metrics.py, evaluation/confusion_matrix.py,
and evaluation/statistical_analysis.py (Phase 5).

Tests:
  - compute_accuracy: perfect preds → 1.0, all wrong → 0.0, partial
  - compute_macro_f1: result in [0, 1]
  - compute_per_class_f1: dict of length num_classes, values in [0, 1]
  - compute_all_metrics: returns expected keys
  - compute_confusion_matrix: shape (C, C), diagonal for perfect preds
  - compute_confidence_interval: mean within bounds, bounds ordered
  - paired_t_test: p-value in [0, 1], returns tuple of two floats
  - mcnemar_test: returns tuple with finite stat and p-value in [0, 1]
  - compare_methods: returns a DataFrame with expected columns
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evaluation.confusion_matrix import compute_confusion_matrix
from evaluation.metrics import (
    compute_accuracy,
    compute_all_metrics,
    compute_macro_f1,
    compute_per_class_f1,
)
from evaluation.statistical_analysis import (
    compute_confidence_interval,
    mcnemar_test,
    paired_t_test,
)

_C = 10  # num classes used in most tests


# ---------------------------------------------------------------------------
# compute_accuracy
# ---------------------------------------------------------------------------

class TestComputeAccuracy:
    def test_perfect_predictions(self):
        preds = [0, 1, 2, 3]
        targets = [0, 1, 2, 3]
        assert compute_accuracy(preds, targets) == pytest.approx(1.0)

    def test_all_wrong(self):
        preds   = [1, 2, 3, 0]
        targets = [0, 1, 2, 3]
        assert compute_accuracy(preds, targets) == pytest.approx(0.0)

    def test_half_correct(self):
        preds   = [0, 1, 2, 9]
        targets = [0, 1, 9, 3]
        assert compute_accuracy(preds, targets) == pytest.approx(0.5)

    def test_single_sample_correct(self):
        assert compute_accuracy([5], [5]) == pytest.approx(1.0)

    def test_single_sample_wrong(self):
        assert compute_accuracy([5], [3]) == pytest.approx(0.0)

    def test_accepts_numpy_arrays(self):
        preds   = np.array([0, 1, 2, 3])
        targets = np.array([0, 1, 2, 3])
        assert compute_accuracy(preds, targets) == pytest.approx(1.0)

    def test_accepts_tensors(self):
        preds   = torch.tensor([0, 1, 2, 3])
        targets = torch.tensor([0, 1, 2, 3])
        acc = compute_accuracy(preds, targets)
        assert acc == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# compute_macro_f1
# ---------------------------------------------------------------------------

class TestComputeMacroF1:
    def test_perfect_score_is_one(self):
        preds   = list(range(_C)) * 10
        targets = list(range(_C)) * 10
        f1 = compute_macro_f1(preds, targets, _C)
        assert f1 == pytest.approx(1.0, abs=1e-6)

    def test_result_in_zero_one_range(self):
        rng = np.random.default_rng(42)
        preds   = rng.integers(0, _C, 100).tolist()
        targets = rng.integers(0, _C, 100).tolist()
        f1 = compute_macro_f1(preds, targets, _C)
        assert 0.0 <= f1 <= 1.0

    def test_result_is_float(self):
        preds   = [0, 1, 2]
        targets = [0, 1, 2]
        f1 = compute_macro_f1(preds, targets, 3)
        assert isinstance(f1, float)


# ---------------------------------------------------------------------------
# compute_per_class_f1
# ---------------------------------------------------------------------------

class TestComputePerClassF1:
    def test_dict_length_equals_num_classes(self):
        class_names = [f"class_{i}" for i in range(_C)]
        preds   = list(range(_C)) * 5
        targets = list(range(_C)) * 5
        result = compute_per_class_f1(preds, targets, _C, class_names)
        assert len(result) == _C

    def test_all_values_in_zero_one_range(self):
        class_names = [f"class_{i}" for i in range(_C)]
        rng = np.random.default_rng(0)
        preds   = rng.integers(0, _C, 80).tolist()
        targets = rng.integers(0, _C, 80).tolist()
        result = compute_per_class_f1(preds, targets, _C, class_names)
        for cls, val in result.items():
            assert 0.0 <= val <= 1.0, f"F1 for {cls} out of range: {val}"

    def test_keys_match_class_names(self):
        class_names = [f"cls_{i}" for i in range(4)]
        preds   = [0, 1, 2, 3]
        targets = [0, 1, 2, 3]
        result = compute_per_class_f1(preds, targets, 4, class_names)
        assert set(result.keys()) == set(class_names)


# ---------------------------------------------------------------------------
# compute_all_metrics
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:
    _CLASS_NAMES = [f"cls_{i}" for i in range(4)]

    def test_has_accuracy_key(self):
        preds   = [0, 1, 2, 3, 0]
        targets = [0, 1, 2, 3, 1]
        metrics = compute_all_metrics(preds, targets, num_classes=4, class_names=self._CLASS_NAMES)
        assert "accuracy" in metrics

    def test_has_macro_f1_key(self):
        preds   = [0, 1, 2, 3, 0]
        targets = [0, 1, 2, 3, 1]
        metrics = compute_all_metrics(preds, targets, num_classes=4, class_names=self._CLASS_NAMES)
        assert "macro_f1" in metrics

    def test_accuracy_matches_standalone(self):
        preds   = [0, 1, 2, 3, 0]
        targets = [0, 1, 2, 3, 1]
        metrics = compute_all_metrics(preds, targets, num_classes=4, class_names=self._CLASS_NAMES)
        assert metrics["accuracy"] == pytest.approx(
            compute_accuracy(preds, targets), abs=1e-6
        )


# ---------------------------------------------------------------------------
# compute_confusion_matrix
# ---------------------------------------------------------------------------

class TestComputeConfusionMatrix:
    def test_shape(self):
        preds   = [0, 1, 2, 0, 1, 2]
        targets = [0, 1, 2, 0, 1, 2]
        cm = compute_confusion_matrix(preds, targets, _C)
        assert cm.shape == (_C, _C)

    def test_diagonal_for_perfect_predictions(self):
        n = _C
        preds   = list(range(n)) * 3
        targets = list(range(n)) * 3
        cm = compute_confusion_matrix(preds, targets, n)
        # Off-diagonal should be zero
        off_diag_sum = cm.sum() - np.trace(cm)
        assert off_diag_sum == 0

    def test_returns_numpy_array(self):
        preds   = [0, 1, 2]
        targets = [0, 1, 1]
        cm = compute_confusion_matrix(preds, targets, 3)
        assert isinstance(cm, np.ndarray)

    def test_row_sums_equal_true_class_counts(self):
        preds   = [0, 0, 1, 2]
        targets = [0, 1, 1, 2]
        cm = compute_confusion_matrix(preds, targets, 3)
        # Row sums = number of ground-truth samples per class
        np.testing.assert_array_equal(cm.sum(axis=1), [1, 2, 1])

    def test_non_negative_entries(self):
        rng = np.random.default_rng(42)
        preds   = rng.integers(0, _C, 50).tolist()
        targets = rng.integers(0, _C, 50).tolist()
        cm = compute_confusion_matrix(preds, targets, _C)
        assert (cm >= 0).all()


# ---------------------------------------------------------------------------
# compute_confidence_interval
# ---------------------------------------------------------------------------

class TestComputeConfidenceInterval:
    def test_lower_le_upper(self):
        scores = [0.8, 0.82, 0.79, 0.81, 0.83, 0.78, 0.80]
        lower, upper = compute_confidence_interval(scores, confidence=0.95)
        assert lower <= upper

    def test_mean_within_bounds(self):
        scores = [0.8, 0.82, 0.79, 0.81, 0.83, 0.78, 0.80]
        lower, upper = compute_confidence_interval(scores, confidence=0.95)
        mean = sum(scores) / len(scores)
        assert lower <= mean <= upper

    def test_returns_two_floats(self):
        scores = [0.7, 0.75, 0.72, 0.74]
        result = compute_confidence_interval(scores)
        assert len(result) == 2
        lower, upper = result
        assert isinstance(lower, float)
        assert isinstance(upper, float)

    def test_wider_interval_at_higher_confidence(self):
        scores = [0.7, 0.75, 0.72, 0.74, 0.73, 0.71]
        lo90, hi90 = compute_confidence_interval(scores, confidence=0.90)
        lo99, hi99 = compute_confidence_interval(scores, confidence=0.99)
        width_90 = hi90 - lo90
        width_99 = hi99 - lo99
        assert width_99 >= width_90


# ---------------------------------------------------------------------------
# paired_t_test
# ---------------------------------------------------------------------------

class TestPairedTTest:
    def test_returns_tuple_of_two(self):
        preds_a = [0, 1, 0, 1, 0]
        preds_b = [1, 0, 1, 0, 1]
        targets = [0, 1, 0, 1, 0]
        result = paired_t_test(preds_a, preds_b, targets)
        assert len(result) == 2

    def test_p_value_in_zero_one(self):
        rng = np.random.default_rng(7)
        preds_a = rng.integers(0, 5, 50).tolist()
        preds_b = rng.integers(0, 5, 50).tolist()
        targets = rng.integers(0, 5, 50).tolist()
        _, p = paired_t_test(preds_a, preds_b, targets)
        assert 0.0 <= p <= 1.0

    def test_identical_preds_p_value_is_nan_or_one(self):
        """If both models produce identical predictions, there's no difference."""
        preds = [0, 1, 2, 0, 1]
        targets = [0, 1, 1, 0, 0]
        t_stat, p_val = paired_t_test(preds, preds, targets)
        # p-value should be 1.0 (or nan) when differences are identically 0
        assert (p_val == pytest.approx(1.0, abs=1e-6)) or np.isnan(p_val)


# ---------------------------------------------------------------------------
# mcnemar_test
# ---------------------------------------------------------------------------

class TestMcnemarTest:
    def test_returns_tuple_of_two(self):
        preds_a = [0, 1, 0, 1, 0, 1]
        preds_b = [1, 0, 1, 0, 1, 0]
        targets = [0, 0, 0, 1, 1, 1]
        result = mcnemar_test(preds_a, preds_b, targets)
        assert len(result) == 2

    def test_p_value_in_zero_one(self):
        rng = np.random.default_rng(42)
        preds_a = rng.integers(0, 3, 60).tolist()
        preds_b = rng.integers(0, 3, 60).tolist()
        targets = rng.integers(0, 3, 60).tolist()
        _, p = mcnemar_test(preds_a, preds_b, targets)
        assert 0.0 <= p <= 1.0

    def test_stat_is_finite(self):
        preds_a = [0, 1, 0, 1, 0, 1]
        preds_b = [1, 0, 1, 0, 1, 0]
        targets = [0, 0, 0, 1, 1, 1]
        stat, _ = mcnemar_test(preds_a, preds_b, targets)
        assert np.isfinite(stat)
