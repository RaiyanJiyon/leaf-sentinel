"""
optimization/optimization_utils.py
------------------------------------
Utility functions for model comparison, size measurement, and
speedup estimation after quantization / export.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# File size
# ---------------------------------------------------------------------------

def get_model_file_size_mb(path: Path) -> float:
    """Return the on-disk file size in megabytes.

    Args:
        path: Path to the model file (.pt, .onnx, .tflite, etc.).

    Returns:
        File size in MB.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return path.stat().st_size / 1e6


# ---------------------------------------------------------------------------
# Output comparison
# ---------------------------------------------------------------------------

def compare_model_outputs(
    model_a: nn.Module,
    model_b: nn.Module,
    num_samples: int = 16,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    atol: float = 1e-2,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare logit outputs of two PyTorch models on random inputs.

    Useful for verifying that dynamic quantization hasn't degraded
    predictions beyond an acceptable tolerance.

    Args:
        model_a:     First model (e.g. FP32 original).
        model_b:     Second model (e.g. INT8 quantized).
        num_samples: Number of random inputs to compare.
        input_shape: NCHW shape of each dummy input.
        atol:        Absolute tolerance for near-equality check.
        seed:        Random seed.

    Returns:
        Dict with keys:
            "mean_abs_diff":   mean |a - b| across all samples/logits
            "max_abs_diff":    maximum element-wise absolute difference
            "pct_within_atol": fraction of logits within `atol`
            "top1_agreement":  fraction where argmax(a) == argmax(b)
    """
    torch.manual_seed(seed)
    model_a_eval = model_a.eval()
    model_b_eval = model_b.eval()

    diffs, max_diffs, top1_agrees = [], [], []

    with torch.no_grad():
        for _ in range(num_samples):
            x = torch.randn(*input_shape)
            out_a = model_a_eval(x).float()
            out_b = model_b_eval(x).float()
            diff = (out_a - out_b).abs()
            diffs.append(diff.mean().item())
            max_diffs.append(diff.max().item())
            top1_agrees.append((out_a.argmax(dim=1) == out_b.argmax(dim=1)).float().mean().item())

    pct_within = float(np.mean([d <= atol for d in diffs]))
    result = {
        "mean_abs_diff":   float(np.mean(diffs)),
        "max_abs_diff":    float(np.max(max_diffs)),
        "pct_within_atol": pct_within,
        "top1_agreement":  float(np.mean(top1_agrees)),
    }
    logger.info(
        "Output comparison | mean_diff=%.4f | max_diff=%.4f | top1_agree=%.1f%%",
        result["mean_abs_diff"],
        result["max_abs_diff"],
        result["top1_agreement"] * 100,
    )
    return result


# ---------------------------------------------------------------------------
# Latency benchmarking (PyTorch CPU)
# ---------------------------------------------------------------------------

def benchmark_pytorch_model(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
    num_warmup: int = 10,
    num_runs: int = 100,
    seed: int = 42,
) -> Dict[str, float]:
    """Measure CPU inference latency for a PyTorch model.

    Args:
        model:       Model to benchmark (will be placed on CPU, eval mode).
        input_shape: NCHW shape.
        num_warmup:  Warm-up iterations (excluded from measurements).
        num_runs:    Measured iterations.
        seed:        Random seed for reproducibility.

    Returns:
        Dict with keys: mean_ms, median_ms, p95_ms, std_ms, fps.
    """
    torch.manual_seed(seed)
    model_cpu = model.cpu().eval()
    dummy_input = torch.zeros(*input_shape)

    # Warm up
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model_cpu(dummy_input)

    # Measure
    latencies_ms = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model_cpu(dummy_input)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms)
    stats = {
        "mean_ms":   float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms":    float(np.percentile(arr, 95)),
        "std_ms":    float(arr.std()),
        "fps":       float(1000.0 / arr.mean()),
    }
    logger.info(
        "PyTorch CPU | mean=%.1fms | median=%.1fms | p95=%.1fms | FPS=%.1f",
        stats["mean_ms"], stats["median_ms"], stats["p95_ms"], stats["fps"],
    )
    return stats


# ---------------------------------------------------------------------------
# Speedup estimation
# ---------------------------------------------------------------------------

def estimate_speedup(
    baseline_stats: Dict[str, float],
    optimized_stats: Dict[str, float],
) -> Dict[str, float]:
    """Compute relative speedup between two latency benchmarks.

    Args:
        baseline_stats:  Stats dict from benchmark_pytorch_model for the
                         unoptimized model.
        optimized_stats: Stats dict from the optimized / quantized model.

    Returns:
        Dict with keys: speedup_mean, speedup_median, latency_reduction_pct.
    """
    def _safe_div(a: float, b: float) -> float:
        return a / b if b > 0 else float("inf")

    speedup = {
        "speedup_mean":           _safe_div(baseline_stats["mean_ms"],   optimized_stats["mean_ms"]),
        "speedup_median":         _safe_div(baseline_stats["median_ms"], optimized_stats["median_ms"]),
        "latency_reduction_pct":  (1 - optimized_stats["mean_ms"] / baseline_stats["mean_ms"]) * 100
                                  if baseline_stats["mean_ms"] > 0 else 0.0,
    }
    logger.info(
        "Speedup | mean=%.2fx | latency_reduction=%.1f%%",
        speedup["speedup_mean"], speedup["latency_reduction_pct"],
    )
    return speedup


# ---------------------------------------------------------------------------
# Size comparison table
# ---------------------------------------------------------------------------

def format_size_comparison(size_map: Dict[str, float]) -> str:
    """Format a model size comparison as a Markdown table.

    Args:
        size_map: Ordered dict of {label: size_mb}.

    Returns:
        Markdown-formatted table string.
    """
    lines = ["| Model | Size (MB) |", "| --- | --- |"]
    for label, mb in size_map.items():
        lines.append(f"| {label} | {mb:.2f} |")
    return "\n".join(lines)
