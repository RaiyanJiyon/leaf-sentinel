"""
deployment/benchmarking_utils.py
----------------------------------
Benchmark result parsing and report generation.

Handles output from two sources:

1. TFLite ``benchmark_model`` CLI tool (ADB / on-device)
   Raw stdout example::
       Loaded model ./student_int8.tflite
       ...
       Warmup runs: 1 / 1
       Average inference timings in us: Warmup: 38145.7, Init: 2891.5,
           Inference: 36402.1
       ...

2. Python ``CPUBenchmark.run()`` result dict
   (already structured — passed through / merged)

Public API
----------
  parse_benchmark_output(raw_output)       → dict
  format_benchmark_report(results, device) → str
  save_benchmark_report(results, path)     → None
  merge_benchmark_reports(*reports)        → dict
  compare_fp32_vs_int8(fp32_results, int8_results) → dict
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


# ===========================================================================
# Parsing
# ===========================================================================

# Patterns for TFLite benchmark_model stdout
_RE_AVG_INFERENCE   = re.compile(r"Inference:\s+([\d.]+)", re.IGNORECASE)
_RE_AVG_WARMUP      = re.compile(r"Warmup:\s+([\d.]+)",   re.IGNORECASE)
_RE_MIN_INFERENCE   = re.compile(r"min:\s+([\d.]+)\s*us", re.IGNORECASE)
_RE_MAX_INFERENCE   = re.compile(r"max:\s+([\d.]+)\s*us", re.IGNORECASE)
_RE_STDDEV          = re.compile(r"std deviation:\s+([\d.]+)\s*us", re.IGNORECASE)
_RE_MEMORY_KB       = re.compile(r"Peak memory footprint.*?:([\d.]+)\s*KB", re.IGNORECASE)
_RE_MEMORY_MB       = re.compile(r"Peak memory footprint.*?:([\d.]+)\s*MB", re.IGNORECASE)
_RE_NUM_RUNS        = re.compile(r"count=([\d]+)",                   re.IGNORECASE)
_RE_LOADED_MODEL    = re.compile(r"Loaded model\s+(.+\.tflite)",     re.IGNORECASE)
_RE_THREADS         = re.compile(r"num_threads\s*=\s*(\d+)",         re.IGNORECASE)


def parse_benchmark_output(raw_output: str) -> Dict:
    """Parse the stdout from TFLite ``benchmark_model`` tool.

    Extracts average inference time (µs → ms), min/max, std deviation,
    warmup time, peak memory, and number of runs.

    Args:
        raw_output: Raw string captured from ``benchmark_model`` stdout/stderr.

    Returns:
        Dict with keys (all optional — present only when parseable):
          ``median_ms``, ``mean_ms``, ``min_ms``, ``max_ms``, ``std_ms``,
          ``warmup_ms``, ``peak_memory_mb``, ``num_runs``,
          ``model_path``, ``num_threads``, ``source``
    """
    result: Dict = {"source": "tflite_benchmark_model"}

    def _us_to_ms(us: Optional[str]) -> Optional[float]:
        return round(float(us) / 1000.0, 3) if us is not None else None

    m = _RE_AVG_INFERENCE.search(raw_output)
    if m:
        result["mean_ms"]   = _us_to_ms(m.group(1))
        result["median_ms"] = result["mean_ms"]   # benchmark_model reports average only

    m = _RE_AVG_WARMUP.search(raw_output)
    if m:
        result["warmup_ms"] = _us_to_ms(m.group(1))

    m = _RE_MIN_INFERENCE.search(raw_output)
    if m:
        result["min_ms"] = _us_to_ms(m.group(1))

    m = _RE_MAX_INFERENCE.search(raw_output)
    if m:
        result["max_ms"] = _us_to_ms(m.group(1))

    m = _RE_STDDEV.search(raw_output)
    if m:
        result["std_ms"] = _us_to_ms(m.group(1))

    # Memory — prefer MB, fallback KB
    m_mb = _RE_MEMORY_MB.search(raw_output)
    m_kb = _RE_MEMORY_KB.search(raw_output)
    if m_mb:
        result["peak_memory_mb"] = round(float(m_mb.group(1)), 3)
    elif m_kb:
        result["peak_memory_mb"] = round(float(m_kb.group(1)) / 1024.0, 3)

    m = _RE_NUM_RUNS.search(raw_output)
    if m:
        result["num_runs"] = int(m.group(1))

    m = _RE_LOADED_MODEL.search(raw_output)
    if m:
        result["model_path"] = m.group(1).strip()

    m = _RE_THREADS.search(raw_output)
    if m:
        result["num_threads"] = int(m.group(1))

    if not result.get("mean_ms"):
        logger.warning(
            "Could not parse inference time from benchmark_model output. "
            "Check that the tool ran successfully."
        )

    return result


# ===========================================================================
# Report formatting
# ===========================================================================

def format_benchmark_report(
    results: Dict,
    device_info: Optional[Dict] = None,
    title: str = "Fed-EdgeCrop Benchmark Report",
) -> str:
    """Format benchmark results as a human-readable string.

    Args:
        results:     Dict from ``CPUBenchmark.run()``, ``ADBBenchmark.run()``,
                     or ``parse_benchmark_output()``.
        device_info: Optional dict with device metadata (name, SoC, OS, etc.).
        title:       Report title string.

    Returns:
        Multi-line formatted report string.
    """
    lines = [
        "=" * 60,
        title,
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "=" * 60,
    ]

    if device_info:
        lines.append("\nDevice Info")
        lines.append("-" * 30)
        for k, v in device_info.items():
            lines.append(f"  {k:<20} {v}")

    lines.append("\nLatency (ms)")
    lines.append("-" * 30)

    def _fmt(key: str, label: str) -> None:
        val = results.get(key)
        if val is not None:
            lines.append(f"  {label:<22} {val:.2f} ms")

    _fmt("median_ms",  "Median")
    _fmt("mean_ms",    "Mean")
    _fmt("min_ms",     "Min")
    _fmt("max_ms",     "Max")
    _fmt("std_ms",     "Std Dev")
    _fmt("warmup_ms",  "Warmup (first run)")
    _fmt("p95_ms",     "P95")
    _fmt("p99_ms",     "P99")

    mem_mb = results.get("peak_memory_mb")
    if mem_mb is not None:
        lines.append("\nMemory")
        lines.append("-" * 30)
        lines.append(f"  {'Peak':<22} {mem_mb:.2f} MB")

    extras = {
        k: v for k, v in results.items()
        if k not in {"median_ms", "mean_ms", "min_ms", "max_ms", "std_ms",
                     "warmup_ms", "p95_ms", "p99_ms", "peak_memory_mb",
                     "source", "num_runs"}
    }
    if extras:
        lines.append("\nDetails")
        lines.append("-" * 30)
        for k, v in extras.items():
            lines.append(f"  {k:<22} {v}")

    num_runs = results.get("num_runs")
    if num_runs:
        lines.append(f"\n  Measured over {num_runs} runs")

    lines.append("=" * 60)
    return "\n".join(lines)


# ===========================================================================
# Save / load
# ===========================================================================

def save_benchmark_report(
    results: Dict,
    output_path: Union[str, Path],
    device_info: Optional[Dict] = None,
    title: str = "Fed-EdgeCrop Benchmark Report",
) -> None:
    """Save benchmark results to JSON and a human-readable ``.txt`` file.

    Writes:
      - ``<output_path>.json``  — structured data
      - ``<output_path>.txt``   — formatted text report

    Args:
        results:     Benchmark results dict.
        output_path: Base path (without extension).
        device_info: Optional device metadata dict.
        title:       Report title.
    """
    base = Path(output_path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device_info": device_info or {},
        "benchmark": results,
    }
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Saved benchmark JSON → %s", json_path)

    txt_path = base.with_suffix(".txt")
    txt_path.write_text(format_benchmark_report(results, device_info, title))
    logger.info("Saved benchmark TXT → %s", txt_path)


# ===========================================================================
# Merging / comparison helpers
# ===========================================================================

def merge_benchmark_reports(*reports: Dict) -> Dict:
    """Merge multiple benchmark result dicts into one flat dict.

    Later keys override earlier ones.  Useful for combining CPU benchmark
    results with ADB results into a single ``benchmark_report.json``.

    Args:
        *reports: Two or more benchmark dicts.

    Returns:
        Merged dict.
    """
    merged: Dict = {}
    for r in reports:
        if r:
            merged.update(r)
    return merged


def compare_fp32_vs_int8(
    fp32_results: Dict,
    int8_results:  Dict,
) -> Dict:
    """Compare FP32 and INT8 benchmark results and compute speedup/compression.

    Args:
        fp32_results: Benchmark dict for the FP32 model.
        int8_results:  Benchmark dict for the INT8 model.

    Returns:
        Dict with keys: ``speedup_median``, ``speedup_mean``,
        ``memory_reduction_ratio``, ``fp32``, ``int8``.
    """
    comparison: Dict = {
        "fp32": fp32_results,
        "int8": int8_results,
    }

    for key, label in [("median_ms", "speedup_median"), ("mean_ms", "speedup_mean")]:
        fp32_val = fp32_results.get(key)
        int8_val = int8_results.get(key)
        if fp32_val and int8_val and int8_val > 0:
            comparison[label] = round(fp32_val / int8_val, 3)

    fp32_mem = fp32_results.get("peak_memory_mb")
    int8_mem = int8_results.get("peak_memory_mb")
    if fp32_mem and int8_mem and int8_mem > 0:
        comparison["memory_reduction_ratio"] = round(fp32_mem / int8_mem, 3)

    return comparison


# ===========================================================================
# Device info helper
# ===========================================================================

def get_local_device_info() -> Dict:
    """Collect basic local hardware info for the benchmark report.

    Returns:
        Dict with ``platform``, ``cpu_count``, ``python_version``.
        Does not raise on missing packages.
    """
    import platform
    import sys

    info: Dict = {
        "platform":       platform.platform(),
        "processor":      platform.processor() or "unknown",
        "cpu_count":      None,
        "python_version": sys.version.split()[0],
        "source":         "local_cpu",
    }

    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass

    try:
        import psutil
        vm = psutil.virtual_memory()
        info["total_ram_gb"] = round(vm.total / (1024 ** 3), 1)
    except ImportError:
        pass

    return info


def get_android_device_info(serial: Optional[str] = None) -> Dict:
    """Query basic device info from a connected Android device via ADB.

    Args:
        serial: ADB device serial (``-s`` flag). If ``None``, uses default.

    Returns:
        Dict with ``manufacturer``, ``model``, ``android_version``,
        ``sdk_version``, ``cpu_abi``. Returns empty dict if ADB is not
        available or device is not connected.
    """
    import shutil
    import subprocess

    if not shutil.which("adb"):
        logger.warning("adb not found in PATH; cannot query device info")
        return {}

    def _getprop(prop: str) -> str:
        cmd = ["adb"]
        if serial:
            cmd += ["-s", serial]
        cmd += ["shell", "getprop", prop]
        try:
            return subprocess.check_output(cmd, timeout=5, text=True).strip()
        except Exception:
            return "unknown"

    return {
        "source":          "android_adb",
        "manufacturer":    _getprop("ro.product.manufacturer"),
        "model":           _getprop("ro.product.model"),
        "android_version": _getprop("ro.build.version.release"),
        "sdk_version":     _getprop("ro.build.version.sdk"),
        "cpu_abi":         _getprop("ro.product.cpu.abi"),
    }
