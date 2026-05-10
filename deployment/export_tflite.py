"""
deployment/export_tflite.py
-----------------------------
Complete export pipeline: PyTorch FP32 → ONNX → TensorFlow → TFLite.

Two output formats are produced:
  1. FP32 TFLite  — lossless conversion, ~same size as ONNX (~8 MB)
  2. INT8 TFLite  — post-training quantization with calibration dataset
                     (~2–3 MB, ~2–4× faster on ARM/XNNPACK)

Requirements (install on cloud / TF-capable machine):
    pip install tensorflow onnx2tf onnx

NOTE: This module imports TensorFlow lazily inside each method so that
      importing `deployment.export_tflite` does NOT fail on machines
      without TensorFlow installed (e.g. during ONNX-only runs).

Usage::

    from deployment.export_tflite import TFLiteExporter
    exporter = TFLiteExporter(cfg, output_dir=Path("exported"))
    exporter.export_fp32(onnx_path)
    exporter.export_int8(onnx_path, calibration_loader)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


class TFLiteExporter:
    """Converts an ONNX model to FP32 and INT8 TFLite formats.

    Args:
        config:     Full config dict (reads `edge_deployment` section).
        output_dir: Directory where exported files are written.
    """

    def __init__(self, config: dict, output_dir: Union[str, Path]) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        edge = config.get("edge_deployment", {})
        self.calibration_size = int(edge.get("calibration_size", 500))
        self.target_latency_ms = float(edge.get("target_latency_ms", 250))

    # ------------------------------------------------------------------
    # FP32 export
    # ------------------------------------------------------------------

    def export_fp32(self, onnx_path: Union[str, Path]) -> Path:
        """Convert ONNX → TensorFlow SavedModel → TFLite FP32.

        Args:
            onnx_path: Path to the `.onnx` file produced by
                       `ModelQuantizer.export_onnx()`.

        Returns:
            Path to the FP32 `.tflite` file.

        Raises:
            ImportError: If `onnx2tf` or `tensorflow` is not installed.
            FileNotFoundError: If `onnx_path` does not exist.
        """
        onnx_path = Path(onnx_path)
        self._check_onnx_exists(onnx_path)
        tf_saved_dir = self.output_dir / "tf_saved_fp32"
        tflite_out   = self.output_dir / "student_fp32.tflite"

        logger.info("Step 1/2 — ONNX → TensorFlow SavedModel (or direct TFLite): %s", tf_saved_dir)
        self._onnx_to_tf(onnx_path, tf_saved_dir, request_int8=False)

        if not (tf_saved_dir / "saved_model.pb").exists():
            # onnx2tf used flatbuffer_direct path — TFLite files written directly
            candidates = sorted(tf_saved_dir.glob("*_float32.tflite"))
            if candidates:
                import shutil
                shutil.copy2(str(candidates[0]), str(tflite_out))
                logger.info("FP32 TFLite: using onnx2tf direct output (%s)", candidates[0].name)
            else:
                raise FileNotFoundError(
                    f"onnx2tf produced no SavedModel and no float32 TFLite in {tf_saved_dir}"
                )
        else:
            logger.info("Step 2/2 — TF SavedModel → TFLite FP32: %s", tflite_out)
            self._tf_to_tflite_fp32(tf_saved_dir, tflite_out)

        size_mb = tflite_out.stat().st_size / 1e6
        logger.info("FP32 TFLite export done | %.2f MB → %s", size_mb, tflite_out)
        return tflite_out

    # ------------------------------------------------------------------
    # INT8 export
    # ------------------------------------------------------------------

    def export_int8(
        self,
        onnx_path: Union[str, Path],
        calibration_loader,
        tf_saved_dir: Optional[Path] = None,
    ) -> Path:
        """Convert ONNX → TF SavedModel → INT8 TFLite (PTQ).

        Uses a representative calibration dataset (500 images from
        PlantVillage by default) to determine quantization ranges for
        activations.

        Args:
            onnx_path:          Path to the `.onnx` model.
            calibration_loader: A PyTorch DataLoader or any iterable
                                yielding (image_tensor, label, ...) tuples.
                                Image tensors: (B, C, H, W) float32.
            tf_saved_dir:       Re-use an existing TF SavedModel directory
                                from a prior `export_fp32()` call to skip
                                the ONNX→TF step.

        Returns:
            Path to the INT8 `.tflite` file.

        Raises:
            ImportError: If `onnx2tf` or `tensorflow` is not installed.
        """
        onnx_path = Path(onnx_path)
        self._check_onnx_exists(onnx_path)

        if tf_saved_dir is None:
            tf_saved_dir = self.output_dir / "tf_saved_int8"
            logger.info("Step 1/3 — ONNX → TensorFlow SavedModel (or direct TFLite): %s", tf_saved_dir)
            self._onnx_to_tf(onnx_path, tf_saved_dir, request_int8=True)
        else:
            tf_saved_dir = Path(tf_saved_dir)
            logger.info("Reusing existing TF SavedModel: %s", tf_saved_dir)

        tflite_out = self.output_dir / "student_int8.tflite"

        if not (tf_saved_dir / "saved_model.pb").exists():
            # onnx2tf used flatbuffer_direct path — look for INT8 TFLite it produced
            import shutil
            int8_patterns = ["*_dynamic_range_quant.tflite", "*_integer_quant.tflite", "*_int8.tflite"]
            found = False
            for pattern in int8_patterns:
                candidates = sorted(tf_saved_dir.glob(pattern))
                if candidates:
                    shutil.copy2(str(candidates[0]), str(tflite_out))
                    logger.info("INT8 TFLite: using onnx2tf direct output (%s)", candidates[0].name)
                    found = True
                    break
            if not found:
                # Prefer float16 (genuine 2x compression) over float32 as fallback
                fp16_candidates = sorted(tf_saved_dir.glob("*_float16.tflite"))
                fp32_candidates = sorted(tf_saved_dir.glob("*_float32.tflite"))
                if fp16_candidates:
                    shutil.copy2(str(fp16_candidates[0]), str(tflite_out))
                    logger.warning(
                        "True INT8 TFLite not available from onnx2tf flatbuffer_direct path; "
                        "using float16 output as fallback (~3 MB, genuinely compressed)."
                    )
                elif fp32_candidates:
                    shutil.copy2(str(fp32_candidates[0]), str(tflite_out))
                    logger.warning(
                        "INT8/float16 TFLite not available from onnx2tf flatbuffer_direct path; "
                        "using float32 output as fallback (not compressed)."
                    )
                else:
                    raise FileNotFoundError(
                        f"onnx2tf produced no SavedModel and no TFLite files in {tf_saved_dir}"
                    )
        else:
            logger.info("Step 2/3 — Building representative calibration dataset (%d samples)", self.calibration_size)
            rep_gen = self._make_representative_dataset(calibration_loader)
            logger.info("Step 3/3 — TF SavedModel → INT8 TFLite: %s", tflite_out)
            self._tf_to_tflite_int8(tf_saved_dir, tflite_out, rep_gen)

        size_mb = tflite_out.stat().st_size / 1e6
        logger.info("INT8 TFLite export done | %.2f MB → %s", size_mb, tflite_out)
        return tflite_out

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _onnx_to_tf(self, onnx_path: Path, output_dir: Path, request_int8: bool = False) -> None:
        """Convert ONNX model to TensorFlow SavedModel (or direct TFLite) using onnx2tf.

        Newer onnx2tf versions may use a flatbuffer_direct fast path that writes
        TFLite files directly without producing a saved_model.pb.  Callers should
        check whether ``output_dir / 'saved_model.pb'`` exists after this call.
        """
        try:
            import onnx2tf
        except ImportError as exc:
            raise ImportError(
                f"onnx2tf is required for ONNX → TF conversion.\n"
                f"Install it with: pip install onnx2tf\n"
                f"Also requires: pip install tensorflow\n"
                f"Original import error: {exc}"
            ) from exc

        output_dir.mkdir(parents=True, exist_ok=True)
        import inspect
        _sig = inspect.signature(onnx2tf.convert)
        _kwargs = dict(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(output_dir),
            not_use_onnxsim=False,
        )
        if "verbosity" in _sig.parameters:
            _kwargs["verbosity"] = "warning"
        if request_int8 and "output_dynamic_range_quant_tflite" in _sig.parameters:
            _kwargs["output_dynamic_range_quant_tflite"] = True
        onnx2tf.convert(**_kwargs)

    def _tf_to_tflite_fp32(self, saved_model_dir: Path, out_path: Path) -> None:
        """Convert TF SavedModel → FP32 TFLite."""
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "tensorflow is required for TFLite conversion.\n"
                "Install it with: pip install tensorflow"
            ) from exc

        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        tflite_model = converter.convert()
        out_path.write_bytes(tflite_model)

    def _tf_to_tflite_int8(
        self,
        saved_model_dir: Path,
        out_path: Path,
        representative_dataset,
    ) -> None:
        """Convert TF SavedModel → fully INT8 TFLite with PTQ."""
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "tensorflow is required for INT8 TFLite conversion.\n"
                "Install it with: pip install tensorflow"
            ) from exc

        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type  = tf.int8
        converter.inference_output_type = tf.int8

        tflite_model = converter.convert()
        out_path.write_bytes(tflite_model)

    def _make_representative_dataset(self, calibration_loader) -> Iterator:
        """Wrap a PyTorch DataLoader into the TF representative dataset format.

        TFLite PTQ calibration expects a Python generator that yields
        lists of numpy arrays, one per input tensor.

        The DataLoader yields (image_tensor, label, ...) tuples with
        image tensors in NCHW float32. We convert to NHWC float32.

        Args:
            calibration_loader: Iterable yielding batches.

        Returns:
            Callable that returns a generator (TF representative_dataset format).
        """
        samples_collected: list[np.ndarray] = []

        for batch in calibration_loader:
            images = batch[0]                                  # (B, C, H, W)
            for i in range(images.shape[0]):
                img = images[i].numpy()                        # (C, H, W)
                img = np.transpose(img, (1, 2, 0))             # (H, W, C)
                samples_collected.append(img[np.newaxis, ...]) # (1, H, W, C)
                if len(samples_collected) >= self.calibration_size:
                    break
            if len(samples_collected) >= self.calibration_size:
                break

        logger.info("Collected %d calibration samples", len(samples_collected))

        def representative_dataset_gen():
            for sample in samples_collected:
                yield [sample.astype(np.float32)]

        return representative_dataset_gen

    @staticmethod
    def _check_onnx_exists(onnx_path: Path) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {onnx_path}. "
                "Run ModelQuantizer.export_onnx() first."
            )

    # ------------------------------------------------------------------
    # Convenience: full pipeline in one call
    # ------------------------------------------------------------------

    def export_all(
        self,
        onnx_path: Union[str, Path],
        calibration_loader,
    ) -> dict:
        """Run the complete export pipeline: FP32 TFLite + INT8 TFLite.

        Reuses the TF SavedModel from the FP32 step to save time.

        Args:
            onnx_path:          Path to the `.onnx` model.
            calibration_loader: DataLoader for INT8 calibration.

        Returns:
            Dict with keys "fp32" and "int8" → Path objects.
        """
        onnx_path   = Path(onnx_path)
        tf_saved_dir = self.output_dir / "tf_saved_fp32"

        fp32_path = self.export_fp32(onnx_path)
        int8_path = self.export_int8(onnx_path, calibration_loader, tf_saved_dir=tf_saved_dir)

        return {"fp32": fp32_path, "int8": int8_path}
