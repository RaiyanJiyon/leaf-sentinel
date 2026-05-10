"""
deployment/deployment_utils.py
--------------------------------
Utilities for building a self-contained deployment package.

The package contains everything needed to run the student model on an
edge device (Android via TFLite, or any Python environment via ONNX):

  model_student_int8.tflite   — INT8 quantised TFLite model (if available)
  model_student.onnx          — ONNX model (FP32, single file)
  preprocessing.py            — image preprocessing helpers
  inference.py                — TFLite inference runner
  class_names.json            — ordered list of class label strings
  model_metadata.json         — input/output specs + expected latency
  requirements_edge.txt       — minimal pip requirements

Public API
----------
  create_deployment_package(tflite_path, onnx_path, output_dir,
                            class_names, benchmark_results)
      → Path   (path to the generated .zip)

  write_model_metadata(output_path, class_names, benchmark_results,
                       onnx_path, tflite_path)
      → dict   (the metadata dict written to disk)

  get_model_input_specs(onnx_path)
      → dict   (shape, dtype, value range, preprocessing)
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)

# Expected model input: 224×224 RGB, normalised with ImageNet stats
_INPUT_SPEC = {
    "format":       "NHWC (TFLite) / NCHW (PyTorch/ONNX)",
    "height":       224,
    "width":        224,
    "channels":     3,
    "dtype":        "float32",
    "value_range":  "[0.0, 1.0] after /255 normalisation",
    "mean":         [0.485, 0.456, 0.406],
    "std":          [0.229, 0.224, 0.225],
    "resize_mode":  "bicubic → centre-crop to 224×224",
}

_OUTPUT_SPEC = {
    "shape":      "[1, num_classes]",
    "dtype":      "float32",
    "activation": "softmax",
    "note":       "Index i corresponds to class_names[i]",
}

# Files from the deployment/ directory to bundle
_BUNDLE_SOURCES = [
    "deployment/preprocessing.py",
    "deployment/inference.py",
    "requirements_edge.txt",
]


# ===========================================================================
# Public helpers
# ===========================================================================

def get_model_input_specs(onnx_path: Optional[Path] = None) -> Dict:
    """Return input/output specs dict.

    If an ONNX model path is provided the dynamic shape is also read from
    the model graph (requires onnx package; silently falls back if absent).

    Args:
        onnx_path: Optional path to the exported ``.onnx`` file.

    Returns:
        Dict with ``input`` and ``output`` sub-dicts.
    """
    specs: Dict = {
        "input":  dict(_INPUT_SPEC),
        "output": dict(_OUTPUT_SPEC),
    }

    if onnx_path and Path(onnx_path).exists():
        try:
            import onnx
            model = onnx.load(str(onnx_path))
            graph_input = model.graph.input[0]
            dims = graph_input.type.tensor_type.shape.dim
            specs["input"]["onnx_shape"] = [
                d.dim_value if d.dim_value > 0 else "dynamic" for d in dims
            ]
            specs["input"]["onnx_name"] = graph_input.name
            logger.info("Read ONNX input spec: %s", specs["input"].get("onnx_shape"))
        except ImportError:
            logger.debug("onnx package not available; skipping ONNX shape inspection")
        except Exception as exc:
            logger.warning("Could not read ONNX input spec: %s", exc)

    return specs


def write_model_metadata(
    output_path: Path,
    class_names: List[str],
    benchmark_results: Optional[Dict] = None,
    onnx_path: Optional[Path] = None,
    tflite_path: Optional[Path] = None,
    extra_fields: Optional[Dict] = None,
) -> Dict:
    """Build and write ``model_metadata.json`` to *output_path*.

    Args:
        output_path:       Destination for the JSON file.
        class_names:       Ordered list of class label strings.
        benchmark_results: Dict produced by ``CPUBenchmark.run()`` or
                           ``ADBBenchmark.run()``. May be ``None``.
        onnx_path:         Path to the ``.onnx`` file (for size + spec).
        tflite_path:       Path to the ``.tflite`` file (for size).
        extra_fields:      Any additional key-value pairs to merge in.

    Returns:
        The metadata dict (also written to *output_path* as JSON).
    """
    specs = get_model_input_specs(onnx_path)

    metadata: Dict = {
        "model_name":    "Fed-EdgeCrop Student (MobileNetV3-Large)",
        "framework":     "TFLite (INT8) / ONNX (FP32)",
        "num_classes":   len(class_names),
        "class_names":   class_names,
        "input_spec":    specs["input"],
        "output_spec":   specs["output"],
    }

    # File sizes
    sizes: Dict = {}
    if onnx_path and Path(onnx_path).exists():
        sizes["onnx_fp32_mb"] = round(Path(onnx_path).stat().st_size / 1e6, 3)
    if tflite_path and Path(tflite_path).exists():
        sizes["tflite_int8_mb"] = round(Path(tflite_path).stat().st_size / 1e6, 3)
    if sizes:
        metadata["model_sizes_mb"] = sizes

    # Benchmark results
    if benchmark_results:
        metadata["benchmark"] = benchmark_results

    if extra_fields:
        metadata.update(extra_fields)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2, default=str))
    logger.info("Wrote model_metadata.json → %s", output_path)
    return metadata


def create_deployment_package(
    output_dir: Path,
    class_names: List[str],
    tflite_path:       Optional[Union[str, Path]] = None,
    onnx_path:         Optional[Union[str, Path]] = None,
    benchmark_results: Optional[Dict]             = None,
    project_root:      Optional[Path]             = None,
) -> Path:
    """Create a self-contained deployment ``.zip`` package.

    The archive structure::

        fed_edge_crop_deployment/
          model_student_int8.tflite   (if tflite_path provided)
          model_student.onnx          (if onnx_path provided)
          class_names.json
          model_metadata.json
          preprocessing.py
          inference.py
          requirements_edge.txt

    Args:
        output_dir:        Directory where the ``.zip`` will be written.
        class_names:       Ordered label strings (36 PlantVillage classes).
        tflite_path:       Path to ``.tflite`` model (optional).
        onnx_path:         Path to ``.onnx`` model (optional).
        benchmark_results: Dict of latency/memory results to embed in
                           ``model_metadata.json``.
        project_root:      Root of the project (for locating bundled source
                           files). Defaults to the parent-parent of this
                           file's location.

    Returns:
        Path to the generated ``.zip`` file.

    Raises:
        ValueError: If neither *tflite_path* nor *onnx_path* is provided.
    """
    tflite_path = Path(tflite_path) if tflite_path else None
    onnx_path   = Path(onnx_path)   if onnx_path   else None

    if tflite_path is None and onnx_path is None:
        raise ValueError("At least one of tflite_path or onnx_path must be provided.")

    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "fed_edge_crop_deployment.zip"

    with tempfile.TemporaryDirectory() as tmpdir:
        pkg = Path(tmpdir) / "fed_edge_crop_deployment"
        pkg.mkdir()

        # ── Model files ──────────────────────────────────────────────────
        if tflite_path and tflite_path.exists():
            shutil.copy2(tflite_path, pkg / "model_student_int8.tflite")
            logger.info("Bundled TFLite model: %s", tflite_path)
        elif tflite_path:
            logger.warning("TFLite model not found at %s — skipping", tflite_path)

        if onnx_path and onnx_path.exists():
            shutil.copy2(onnx_path, pkg / "model_student.onnx")
            logger.info("Bundled ONNX model: %s", onnx_path)
        elif onnx_path:
            logger.warning("ONNX model not found at %s — skipping", onnx_path)

        # ── class_names.json ─────────────────────────────────────────────
        (pkg / "class_names.json").write_text(
            json.dumps(class_names, indent=2)
        )

        # ── model_metadata.json ──────────────────────────────────────────
        write_model_metadata(
            output_path       = pkg / "model_metadata.json",
            class_names       = class_names,
            benchmark_results = benchmark_results,
            onnx_path         = onnx_path,
            tflite_path       = tflite_path,
        )

        # ── Source files from project ────────────────────────────────────
        for rel in _BUNDLE_SOURCES:
            src = project_root / rel
            dst_name = Path(rel).name
            if src.exists():
                shutil.copy2(src, pkg / dst_name)
            else:
                logger.warning("Bundle source not found: %s", src)

        # ── Zip it ───────────────────────────────────────────────────────
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(pkg.rglob("*")):
                if file.is_file():
                    arcname = file.relative_to(tmpdir)
                    zf.write(file, arcname)

    zip_size_mb = zip_path.stat().st_size / 1e6
    logger.info("Created deployment package: %s (%.2f MB)", zip_path, zip_size_mb)
    return zip_path


# ===========================================================================
# CLI helper
# ===========================================================================

def _main() -> None:
    """Quick smoke-test / standalone usage."""
    import argparse
    import sys

    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from data.class_mapping import PLANTVILLAGE_CLASSES

    p = argparse.ArgumentParser(description="Create a Fed-EdgeCrop deployment package.")
    p.add_argument("--onnx",    type=Path, default=None, help="Path to .onnx model")
    p.add_argument("--tflite",  type=Path, default=None, help="Path to .tflite model")
    p.add_argument("--output",  type=Path, default=Path("exported/deployment"))
    args = p.parse_args()

    if args.onnx is None and args.tflite is None:
        p.error("Provide at least --onnx or --tflite")

    zip_path = create_deployment_package(
        output_dir   = args.output,
        class_names  = PLANTVILLAGE_CLASSES,
        tflite_path  = args.tflite,
        onnx_path    = args.onnx,
    )
    print(f"Package created: {zip_path}")


if __name__ == "__main__":
    _main()
