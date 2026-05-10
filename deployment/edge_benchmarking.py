"""
deployment/edge_benchmarking.py
---------------------------------
Latency and memory benchmarking for TFLite models on two targets:

1. CPUBenchmark  — runs on the local machine using `tflite-runtime`
                   (or full TF).  Uses `time.perf_counter` for wall
                   time and `tracemalloc` for peak memory.
                   Protocol: 10 warm-up + 100 measured runs.

2. ADBBenchmark  — pushes the TFLite model to an Android device via
                   ADB and runs TFLite's `benchmark_model` binary.
                   Requires:
                     • Android device with USB debugging enabled
                     • ADB installed: `sudo apt install adb`  (or
                       Android SDK Platform-Tools)
                     • `benchmark_model` binary on device at
                       `/data/local/tmp/benchmark_model`
                   The Samsung Galaxy A31 is the primary target.

Usage::

    from deployment.edge_benchmarking import CPUBenchmark, ADBBenchmark

    cpu = CPUBenchmark("exported/student_int8.tflite", num_threads=4)
    stats = cpu.run()
    print(stats)

    adb = ADBBenchmark("exported/student_int8.tflite", num_threads=4)
    if adb.is_device_connected():
        adb_stats = adb.run()
"""

from __future__ import annotations

import logging
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

_WARMUP_RUNS   = 10
_MEASURE_RUNS  = 100
_INPUT_SHAPE   = (1, 224, 224, 3)   # NHWC — TFLite convention


# ===========================================================================
# CPU Benchmark
# ===========================================================================

class CPUBenchmark:
    """Benchmark a TFLite model's latency and memory on local CPU.

    Args:
        model_path:  Path to the `.tflite` model file.
        num_threads: Number of CPU inference threads.
        num_warmup:  Warm-up iterations (not counted in stats).
        num_runs:    Measured iterations.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        num_threads: int = 4,
        num_warmup: int = _WARMUP_RUNS,
        num_runs:   int = _MEASURE_RUNS,
    ) -> None:
        self.model_path  = Path(model_path)
        self.num_threads = num_threads
        self.num_warmup  = num_warmup
        self.num_runs    = num_runs

    def run(self) -> Dict[str, float]:
        """Execute the benchmark and return statistics.

        Returns:
            Dict with keys:
                mean_ms      — mean wall-clock latency (ms)
                median_ms    — median latency (ms)
                p95_ms       — 95th-percentile latency (ms)
                std_ms       — standard deviation (ms)
                fps          — frames per second (1000 / mean_ms)
                peak_mem_mb  — peak memory usage during inference (MB)
                num_runs     — number of measured iterations

        Raises:
            ImportError:      If no TFLite runtime is available.
            FileNotFoundError: If the model file does not exist.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")

        interp = self._load_interpreter()
        dummy_input = self._make_dummy_input(interp)

        logger.info(
            "CPU benchmark | model=%s | threads=%d | warmup=%d | runs=%d",
            self.model_path.name, self.num_threads, self.num_warmup, self.num_runs,
        )

        # Warm up (not measured)
        for _ in range(self.num_warmup):
            self._invoke(interp, dummy_input)

        # Measure latency + peak memory
        tracemalloc.start()
        latencies_ms: List[float] = []
        for _ in range(self.num_runs):
            t0 = time.perf_counter()
            self._invoke(interp, dummy_input)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        arr = np.array(latencies_ms)
        stats: Dict[str, float] = {
            "mean_ms":    float(arr.mean()),
            "median_ms":  float(np.median(arr)),
            "p95_ms":     float(np.percentile(arr, 95)),
            "std_ms":     float(arr.std()),
            "fps":        float(1000.0 / arr.mean()),
            "peak_mem_mb": float(peak_bytes / 1e6),
            "num_runs":   float(self.num_runs),
        }

        logger.info(
            "CPU result | mean=%.1fms | median=%.1fms | p95=%.1fms | "
            "FPS=%.1f | peak_mem=%.1fMB",
            stats["mean_ms"], stats["median_ms"], stats["p95_ms"],
            stats["fps"], stats["peak_mem_mb"],
        )
        return stats

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_interpreter(self):
        """Load TFLite interpreter (tflite-runtime preferred over full TF)."""
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
            except ImportError as exc:
                raise ImportError(
                    "A TFLite runtime is needed for CPU benchmarking.\n"
                    "  pip install tflite-runtime    (recommended)\n"
                    "  pip install tensorflow"
                ) from exc

        interp = Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads,
        )
        interp.allocate_tensors()
        return interp

    def _make_dummy_input(self, interp) -> np.ndarray:
        """Create a zero-filled dummy input matching the model's expected shape."""
        inp_detail = interp.get_input_details()[0]
        shape = tuple(inp_detail["shape"])
        dtype = inp_detail["dtype"]
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def _invoke(interp, dummy_input: np.ndarray) -> None:
        inp_idx = interp.get_input_details()[0]["index"]
        interp.set_tensor(inp_idx, dummy_input)
        interp.invoke()


# ===========================================================================
# ADB (Android) Benchmark
# ===========================================================================

class ADBBenchmark:
    """Benchmark a TFLite model on an Android device via ADB.

    This class uses the `benchmark_model` binary that must be pre-installed
    on the target device at `/data/local/tmp/benchmark_model`.

    Primary target: Samsung Galaxy A31 (Helio G80, ARM Cortex-A75/A55).

    Setup instructions:
        1. Enable Developer Options on the Android device.
        2. Enable USB Debugging in Developer Options.
        3. Connect the device via USB.
        4. Install ADB: `sudo apt install adb`  (Ubuntu/Debian)
           OR download Android Platform-Tools.
        5. Verify connection: `adb devices`
        6. Push the benchmark binary (if not already present):
               adb push /path/to/benchmark_model /data/local/tmp/
               adb shell chmod +x /data/local/tmp/benchmark_model

    Args:
        model_path:          Local path to the `.tflite` model file.
        device_model_dir:    Directory on device where model will be pushed.
        benchmark_bin:       Path to `benchmark_model` binary on device.
        num_threads:         Number of CPU threads for the benchmark.
        num_runs:            Number of inference runs.
        adb_executable:      ADB binary name / path.
    """

    _DEVICE_MODEL_DIR = "/data/local/tmp"
    _BENCHMARK_BIN    = "/data/local/tmp/benchmark_model"

    def __init__(
        self,
        model_path: Union[str, Path],
        device_model_dir: str  = _DEVICE_MODEL_DIR,
        benchmark_bin:    str  = _BENCHMARK_BIN,
        num_threads:      int  = 4,
        num_runs:         int  = _MEASURE_RUNS,
        adb_executable:   str  = "adb",
    ) -> None:
        self.model_path       = Path(model_path)
        self.device_model_dir = device_model_dir
        self.benchmark_bin    = benchmark_bin
        self.num_threads      = num_threads
        self.num_runs         = num_runs
        self.adb               = adb_executable

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_device_connected(self) -> bool:
        """Return True if at least one ADB device is connected and authorised.

        Returns False (with a warning) if ADB is not installed.
        """
        try:
            result = subprocess.run(
                [self.adb, "devices"],
                capture_output=True, text=True, timeout=10,
            )
        except FileNotFoundError:
            logger.warning("ADB not found. Install it with: sudo apt install adb")
            return False
        except subprocess.TimeoutExpired:
            logger.warning("ADB devices command timed out")
            return False

        lines = [
            ln.strip()
            for ln in result.stdout.splitlines()
            if ln.strip() and not ln.startswith("List of")
        ]
        if not lines:
            logger.info("No Android devices connected (or device not authorised)")
            return False

        logger.info("ADB device(s) detected: %s", lines)
        return True

    def run(self, push_model: bool = True) -> Dict[str, float]:
        """Push model to device and run the ADB benchmark.

        Args:
            push_model: If True, push the TFLite file to the device
                        before benchmarking.

        Returns:
            Dict with keys:
                mean_ms    — mean latency (ms)
                median_ms  — median latency (ms)
                p95_ms     — 95th-percentile latency (ms)
                std_ms     — standard deviation (ms)
                fps        — frames per second
                num_runs   — requested run count (actual may differ)
                device_id  — connected device serial

        Raises:
            RuntimeError:     If no device is connected or benchmark fails.
            FileNotFoundError: If the local model file does not exist.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")

        if not self.is_device_connected():
            raise RuntimeError(
                "No Android device connected. "
                "Connect the Samsung Galaxy A31 via USB with debugging enabled."
            )

        device_id = self._get_device_id()
        device_model_path = f"{self.device_model_dir}/{self.model_path.name}"

        if push_model:
            logger.info("Pushing model to device → %s", device_model_path)
            self._adb_run(["push", str(self.model_path), device_model_path])

        logger.info(
            "Running benchmark on device %s | threads=%d | runs=%d",
            device_id, self.num_threads, self.num_runs,
        )
        cmd_output = self._adb_shell(
            f"{self.benchmark_bin} "
            f"--graph={device_model_path} "
            f"--num_runs={self.num_runs} "
            f"--num_threads={self.num_threads}"
        )

        stats = self._parse_benchmark_output(cmd_output, device_id)
        logger.info(
            "ADB result | mean=%.1fms | p95=%.1fms | FPS=%.1f",
            stats["mean_ms"], stats["p95_ms"], stats["fps"],
        )
        return stats

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _adb_run(self, args: List[str], timeout: int = 60) -> str:
        """Run `adb <args>` and return stdout."""
        result = subprocess.run(
            [self.adb] + args,
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ADB command failed: {' '.join(args)}\n{result.stderr}"
            )
        return result.stdout

    def _adb_shell(self, cmd: str, timeout: int = 120) -> str:
        """Run `adb shell <cmd>` and return stdout."""
        return self._adb_run(["shell", cmd], timeout=timeout)

    def _get_device_id(self) -> str:
        """Return the serial of the first connected device."""
        output = self._adb_run(["devices"])
        for line in output.splitlines():
            line = line.strip()
            if line and not line.startswith("List of") and "\tdevice" in line:
                return line.split("\t")[0]
        return "unknown"

    @staticmethod
    def _parse_benchmark_output(output: str, device_id: str) -> Dict[str, float]:
        """Parse `benchmark_model` stdout into a stats dict.

        benchmark_model prints lines like:
            INFO: count=100 first=23456 curr=22890 min=21034 max=45678 avg=23100 std=890

        We extract avg (mean) and std from the last such line.
        """
        mean_ms = std_ms = 0.0
        for line in output.splitlines():
            if "avg=" in line and "count=" in line:
                parts = {
                    p.split("=")[0].strip(): p.split("=")[1].strip()
                    for p in line.replace(",", " ").split()
                    if "=" in p
                }
                try:
                    # benchmark_model reports times in microseconds
                    mean_ms = float(parts.get("avg", 0)) / 1000.0
                    std_ms  = float(parts.get("std", 0)) / 1000.0
                except ValueError:
                    pass

        if mean_ms == 0.0:
            logger.warning(
                "Could not parse benchmark_model output; raw:\n%s", output
            )

        # p95 estimated as mean + 1.645 * std (normal approximation)
        p95_ms = mean_ms + 1.645 * std_ms

        return {
            "mean_ms":   mean_ms,
            "median_ms": mean_ms,   # benchmark_model doesn't report median
            "p95_ms":    p95_ms,
            "std_ms":    std_ms,
            "fps":       1000.0 / mean_ms if mean_ms > 0 else 0.0,
            "num_runs":  float(_MEASURE_RUNS),
            "device_id": device_id,
        }
