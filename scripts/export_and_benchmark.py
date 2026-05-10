#!/usr/bin/env python3
"""
scripts/export_and_benchmark.py
---------------------------------
CLI entry point for Phase 7: Edge Optimization & Export.

Pipeline executed:
  1. Load the trained student model from a checkpoint.
  2. Export to ONNX (always).
  3. Apply PyTorch dynamic INT8 quantization and save .pt.
  4. (Requires TF) Convert ONNX → TFLite FP32 and INT8.
  5. Benchmark on CPU (always) and optionally on Android via ADB.
  6. Save a JSON report to the output directory.

Usage examples::

    # Basic: ONNX export + CPU benchmark only
    python scripts/export_and_benchmark.py \\
        --checkpoint results/experiment-5/fedavg_noniid_kd_2026-05-08/checkpoints/best_global.pt \\
        --output     exported/

    # Full pipeline with TFLite + ADB device benchmark
    python scripts/export_and_benchmark.py \\
        --checkpoint results/experiment-5/fedavg_noniid_kd_2026-05-08/checkpoints/best_global.pt \\
        --output     exported/ \\
        --benchmark  device

    # Use a specific config file
    python scripts/export_and_benchmark.py \\
        --checkpoint results/... \\
        --config     config/config.yaml \\
        --output     exported/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when called as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.config_loader import load_config
from models.model_factory import get_student
from optimization.quantizer import ModelQuantizer
from optimization.optimization_utils import (
    benchmark_pytorch_model,
    compare_model_outputs,
    estimate_speedup,
    get_model_file_size_mb,
)
from utils.logging_utils import setup_root_logger
from utils.results_manager import save_json


logger = logging.getLogger("export_and_benchmark")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export student model to ONNX / TFLite and benchmark on CPU / Android.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint", required=True, type=Path,
        help="Path to the student model checkpoint (.pt file).",
    )
    p.add_argument(
        "--config", default="config/config.yaml", type=Path,
        help="Path to config.yaml.",
    )
    p.add_argument(
        "--output", default="exported", type=Path,
        help="Directory to write exported models and benchmark report.",
    )
    p.add_argument(
        "--benchmark",
        choices=["cpu", "device", "both", "none"],
        default="cpu",
        help=(
            "Benchmark targets.\n"
            "  cpu    — local CPU latency benchmark (always available)\n"
            "  device — Android device via ADB (requires USB debugging)\n"
            "  both   — cpu + device\n"
            "  none   — export only, no benchmark"
        ),
    )
    p.add_argument(
        "--skip-tflite", action="store_true",
        help="Skip TFLite conversion (useful when TensorFlow is not installed).",
    )
    p.add_argument(
        "--skip-int8-quant", action="store_true",
        help="Skip PyTorch dynamic INT8 quantization.",
    )
    p.add_argument(
        "--num-threads", type=int, default=None,
        help="Override benchmark_threads from config.",
    )
    p.add_argument(
        "--num-runs", type=int, default=None,
        help="Override benchmark_runs from config.",
    )
    p.add_argument(
        "--opset", type=int, default=17,
        help="ONNX opset version (17 = legacy TorchScript exporter default).",
    )
    p.add_argument(
        "--data-root", type=Path, default=None,
        help="Override path to PlantVillage dataset root used for TFLite INT8 calibration.",
    )
    return p.parse_args(argv)


# ===========================================================================
# Steps
# ===========================================================================

def load_student(checkpoint: Path, cfg: dict):
    """Load student model weights from checkpoint."""
    import torch
    from models.model_utils import ModelCheckpoint

    device = "cpu"  # export always on CPU
    student = get_student(cfg, device)
    ModelCheckpoint.load_for_inference(checkpoint, student, device=device)
    student.eval()
    logger.info("Student loaded from %s", checkpoint)
    return student


def step_onnx(student, cfg: dict, output_dir: Path, opset: int) -> Path:
    """Export student to ONNX."""
    qz = ModelQuantizer(student, cfg)
    onnx_path = output_dir / "student_fp32.onnx"
    return qz.export_onnx(onnx_path, opset_version=opset)


def step_dynamic_int8(student, cfg: dict, output_dir: Path) -> Path:
    """Apply PyTorch dynamic INT8 quantization."""
    qz = ModelQuantizer(student, cfg)
    quant_path = output_dir / "student_int8_dynamic.pt"
    return qz.quantize_dynamic(quant_path)


def step_tflite(onnx_path: Path, cfg: dict, output_dir: Path, student, plantvillage_root: Path):
    """Convert ONNX → TFLite FP32 + INT8."""
    from deployment.export_tflite import TFLiteExporter
    from optimization.quantizer import ModelQuantizer

    exporter = TFLiteExporter(cfg, output_dir=output_dir)
    qz = ModelQuantizer(student, cfg)

    logger.info("Building calibration dataset from %s", plantvillage_root)
    cal_loader = qz.get_calibration_dataset(plantvillage_root)
    return exporter.export_all(onnx_path, cal_loader)


def step_cpu_benchmark(tflite_paths: dict, cfg: dict, num_threads: int, num_runs: int) -> dict:
    """Benchmark TFLite models on local CPU."""
    from deployment.edge_benchmarking import CPUBenchmark

    results = {}
    for fmt, path in tflite_paths.items():
        if path is None or not Path(path).exists():
            logger.warning("Skipping CPU benchmark for %s (file not found)", fmt)
            continue
        bench = CPUBenchmark(path, num_threads=num_threads, num_runs=num_runs)
        try:
            results[fmt] = bench.run()
        except ImportError as exc:
            logger.warning("CPU benchmark skipped (%s): %s", fmt, exc)
    return results


def step_device_benchmark(tflite_paths: dict, num_threads: int, num_runs: int) -> dict:
    """Benchmark TFLite models on Android device via ADB."""
    from deployment.edge_benchmarking import ADBBenchmark

    results = {}
    for fmt, path in tflite_paths.items():
        if path is None or not Path(path).exists():
            logger.warning("Skipping ADB benchmark for %s (file not found)", fmt)
            continue
        bench = ADBBenchmark(path, num_threads=num_threads, num_runs=num_runs)
        if not bench.is_device_connected():
            logger.warning(
                "ADB device not connected — skipping device benchmark for %s.\n"
                "Connect the Samsung Galaxy A31 with USB Debugging enabled and retry.", fmt
            )
            continue
        try:
            results[fmt] = bench.run()
        except RuntimeError as exc:
            logger.error("ADB benchmark failed for %s: %s", fmt, exc)
    return results


def step_pytorch_benchmark(student, cfg: dict, num_runs: int) -> dict:
    """Benchmark FP32 student on CPU via PyTorch."""
    from optimization.quantizer import ModelQuantizer

    qz = ModelQuantizer(student, cfg)
    fp32_stats   = benchmark_pytorch_model(student, num_runs=num_runs)
    int8_model   = qz.get_quantized_model()
    int8_stats   = benchmark_pytorch_model(int8_model, num_runs=num_runs)

    comparison = compare_model_outputs(student, int8_model)
    speedup     = estimate_speedup(fp32_stats, int8_stats)

    return {
        "fp32_pytorch": fp32_stats,
        "int8_pytorch_dynamic": int8_stats,
        "quantization_output_comparison": comparison,
        "speedup": speedup,
    }


# ===========================================================================
# Main
# ===========================================================================

def main(argv=None) -> None:
    args = parse_args(argv)

    # ── Setup ──────────────────────────────────────────────────────────
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_root_logger(output_dir, level="INFO")

    cfg = load_config(str(args.config))
    edge_cfg = cfg.get("edge_deployment", {})

    num_threads = args.num_threads or int(edge_cfg.get("benchmark_threads", 4))
    num_runs    = args.num_runs    or int(edge_cfg.get("benchmark_runs",    100))

    logger.info("=" * 60)
    logger.info("Phase 7: Edge Optimization & Export")
    logger.info("  checkpoint  : %s", args.checkpoint)
    logger.info("  output dir  : %s", output_dir)
    logger.info("  benchmark   : %s", args.benchmark)
    logger.info("  threads     : %d", num_threads)
    logger.info("  runs        : %d", num_runs)
    logger.info("=" * 60)

    t_start = time.time()
    report: dict = {
        "checkpoint": str(args.checkpoint),
        "config":     str(args.config),
        "output_dir": str(output_dir),
        "model_sizes_mb": {},
        "pytorch_benchmark": {},
        "cpu_benchmark": {},
        "device_benchmark": {},
    }

    # ── Load model ─────────────────────────────────────────────────────
    student = load_student(args.checkpoint, cfg)

    # ── ONNX export ────────────────────────────────────────────────────
    logger.info("\n[1/5] ONNX Export")
    onnx_path = step_onnx(student, cfg, output_dir, opset=args.opset)
    report["model_sizes_mb"]["onnx_fp32"] = get_model_file_size_mb(onnx_path)
    logger.info("ONNX: %.2f MB", report["model_sizes_mb"]["onnx_fp32"])

    # ── Dynamic INT8 quantization ──────────────────────────────────────
    if not args.skip_int8_quant:
        logger.info("\n[2/5] PyTorch Dynamic INT8 Quantization")
        int8_pt_path = step_dynamic_int8(student, cfg, output_dir)
        report["model_sizes_mb"]["int8_dynamic_pt"] = get_model_file_size_mb(int8_pt_path)
        logger.info("INT8 .pt: %.2f MB", report["model_sizes_mb"]["int8_dynamic_pt"])
    else:
        int8_pt_path = None
        logger.info("[2/5] Dynamic INT8 quantization skipped (--skip-int8-quant)")

    # ── PyTorch latency benchmark ──────────────────────────────────────
    logger.info("\n[3/5] PyTorch CPU Latency Comparison")
    report["pytorch_benchmark"] = step_pytorch_benchmark(student, cfg, num_runs=num_runs)

    # ── TFLite conversion ──────────────────────────────────────────────
    tflite_paths: dict = {}
    if not args.skip_tflite:
        logger.info("\n[4/5] TFLite Conversion (ONNX → TF → TFLite FP32 + INT8)")
        plantvillage_root = (
            args.data_root
            if args.data_root is not None
            else Path(cfg["data"]["local_sample_plantvillage"])
        )
        try:
            tflite_result = step_tflite(onnx_path, cfg, output_dir, student, plantvillage_root)
            tflite_paths  = tflite_result
            for fmt, path in tflite_paths.items():
                size = get_model_file_size_mb(path)
                report["model_sizes_mb"][f"tflite_{fmt}"] = size
                logger.info("TFLite %s: %.2f MB", fmt, size)
        except Exception as exc:
            import traceback
            logger.warning(
                "[4/5] TFLite conversion failed: %s: %s\n"
                "  To run TFLite conversion, install on a TF-capable machine:\n"
                "    pip install tensorflow onnx2tf\n"
                "  Full traceback:\n%s",
                type(exc).__name__, exc,
                traceback.format_exc()
            )
    else:
        logger.info("[4/5] TFLite conversion skipped (--skip-tflite)")

    # ── Benchmark ──────────────────────────────────────────────────────
    logger.info("\n[5/5] Benchmarking")
    run_cpu    = args.benchmark in ("cpu", "both")
    run_device = args.benchmark in ("device", "both")

    if run_cpu and tflite_paths:
        report["cpu_benchmark"] = step_cpu_benchmark(
            tflite_paths, cfg, num_threads=num_threads, num_runs=num_runs
        )
    elif run_cpu:
        logger.info("CPU TFLite benchmark skipped (no TFLite files produced)")

    if run_device and tflite_paths:
        report["device_benchmark"] = step_device_benchmark(
            tflite_paths, num_threads=num_threads, num_runs=num_runs
        )
    elif run_device:
        logger.info("ADB benchmark skipped (no TFLite files produced)")

    # ── Save report ────────────────────────────────────────────────────
    report["elapsed_s"] = round(time.time() - t_start, 1)
    report_path = output_dir / "benchmark_report.json"
    save_json(report, report_path)

    # ── Summary ────────────────────────────────────────────────────────
    logger.info("\n%s", "=" * 60)
    logger.info("Phase 7 Summary")
    logger.info("  Elapsed : %.1f s", report["elapsed_s"])
    logger.info("  Sizes   :")
    for label, mb in report["model_sizes_mb"].items():
        logger.info("    %-25s %.2f MB", label, mb)
    if report["pytorch_benchmark"].get("fp32_pytorch"):
        fp32_ms = report["pytorch_benchmark"]["fp32_pytorch"]["mean_ms"]
        int8_ms = report["pytorch_benchmark"]["int8_pytorch_dynamic"]["mean_ms"]
        logger.info("  PyTorch latency:")
        logger.info("    FP32 : %.1f ms | INT8-dynamic : %.1f ms", fp32_ms, int8_ms)
    logger.info("  Report  : %s", report_path)
    logger.info("=" * 60)

    # Check target latency (from config)
    target_ms = float(edge_cfg.get("target_latency_ms", 250))
    cpu_bench = report.get("cpu_benchmark", {})
    for fmt, stats in cpu_bench.items():
        mean_ms = stats.get("mean_ms", float("inf"))
        ok = mean_ms <= target_ms
        logger.info(
            "  Target %.0fms (%s): %.1fms → %s",
            target_ms, fmt, mean_ms, "PASS" if ok else "FAIL",
        )


if __name__ == "__main__":
    main()
