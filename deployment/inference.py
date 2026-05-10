"""
deployment/inference.py
------------------------
End-to-end TFLite inference helper.

Wraps a loaded TFLite model (FP32 or INT8) to run predictions on
pre-processed images using `deployment.preprocessing`.

Requires the `tflite-runtime` package (lightweight, no full TF needed):
    pip install tflite-runtime

OR the full TensorFlow package:
    pip install tensorflow

Usage::

    from deployment.inference import TFLiteInferenceRunner
    runner = TFLiteInferenceRunner("exported/student_int8.tflite", num_threads=4)
    preds  = runner.predict_image("leaf.jpg", top_k=3)
    # [{'class_index': 7, 'class_name': 'Tomato___Late_blight', 'confidence': 0.92}, ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from deployment.preprocessing import postprocess_output, preprocess_image

logger = logging.getLogger(__name__)


def _load_interpreter(model_path: Path, num_threads: int = 1):
    """Load a TFLite interpreter, preferring tflite-runtime over full TF.

    Args:
        model_path:  Path to the .tflite model file.
        num_threads: Number of CPU threads for inference.

    Returns:
        Allocated `tf.lite.Interpreter` (or `tflite_runtime.Interpreter`).

    Raises:
        ImportError: If neither tflite-runtime nor tensorflow is installed.
    """
    try:
        from tflite_runtime.interpreter import Interpreter
        logger.debug("Using tflite-runtime interpreter")
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
            logger.debug("Using tf.lite.Interpreter (full TensorFlow)")
        except ImportError as exc:
            raise ImportError(
                "A TFLite runtime is required for inference. Install one of:\n"
                "  pip install tflite-runtime   (recommended – lightweight)\n"
                "  pip install tensorflow"
            ) from exc

    interp = Interpreter(model_path=str(model_path), num_threads=num_threads)
    interp.allocate_tensors()
    return interp


class TFLiteInferenceRunner:
    """Runs inference using a compiled TFLite model."""

    def __init__(
        self,
        model_path: Union[str, Path],
        num_threads: int = 4,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """
        Args:
            model_path:   Path to the .tflite model file.
            num_threads:  CPU threads to use for inference.
            class_names:  Optional label list for human-readable output.
        """
        self.model_path = Path(model_path)
        self.num_threads = num_threads
        self.class_names = class_names

        self._interp = _load_interpreter(self.model_path, num_threads)
        self._input_details  = self._interp.get_input_details()
        self._output_details = self._interp.get_output_details()

        inp = self._input_details[0]
        logger.info(
            "TFLite model loaded | input=%s dtype=%s | model=%s",
            inp["shape"], inp["dtype"].__name__, self.model_path.name,
        )

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def run(self, input_array: np.ndarray) -> np.ndarray:
        """Run raw inference on a pre-processed NHWC float32 array.

        Args:
            input_array: Float32 numpy array of shape (1, H, W, 3).

        Returns:
            Raw logit array of shape (1, num_classes).

        Raises:
            ValueError: If the input shape doesn't match the model.
        """
        expected = tuple(self._input_details[0]["shape"])
        if input_array.shape != expected:
            raise ValueError(
                f"Input shape {input_array.shape} doesn't match model input {expected}"
            )

        # INT8 models expect quantized int8 input — apply scale/zero_point if needed.
        inp_detail = self._input_details[0]
        if inp_detail["dtype"] == np.int8:
            scale, zero_point = inp_detail["quantization"]
            if scale == 0:
                scale = 1.0
            input_array = (input_array / scale + zero_point).astype(np.int8)

        self._interp.set_tensor(inp_detail["index"], input_array)
        self._interp.invoke()

        out_detail = self._output_details[0]
        output = self._interp.get_tensor(out_detail["index"]).astype(np.float32)

        # Dequantize output if needed.
        if out_detail["dtype"] == np.int8:
            scale, zero_point = out_detail["quantization"]
            if scale == 0:
                scale = 1.0
            output = (output.astype(np.float32) - zero_point) * scale

        return output

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def predict_image(
        self,
        source: Union[str, Path, np.ndarray],
        top_k: int = 5,
        image_size: int = 224,
    ) -> List[dict]:
        """Preprocess + run + postprocess in one call.

        Args:
            source:     File path or uint8 RGB numpy array.
            top_k:      Number of top predictions to return.
            image_size: Target crop size.

        Returns:
            List of prediction dicts (see `postprocess_output`).
        """
        inp = preprocess_image(source, image_size)              # (1, H, W, 3)
        raw = self.run(inp)                                     # (1, num_classes)
        return postprocess_output(raw, top_k=top_k, class_names=self.class_names)

    def predict_batch(
        self,
        sources: List[Union[str, Path, np.ndarray]],
        top_k: int = 5,
        image_size: int = 224,
    ) -> List[List[dict]]:
        """Run predict_image for each item in a list.

        TFLite models are typically compiled for batch=1. Each image is
        inferred separately and results are collected into a list.

        Args:
            sources:    List of file paths or uint8 RGB arrays.
            top_k:      Top-k per image.
            image_size: Target crop size.

        Returns:
            List of prediction lists, one per input.
        """
        return [self.predict_image(src, top_k=top_k, image_size=image_size) for src in sources]

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def input_shape(self) -> tuple:
        """Expected input tensor shape, e.g. (1, 224, 224, 3)."""
        return tuple(self._input_details[0]["shape"])

    @property
    def num_classes(self) -> int:
        """Number of output classes."""
        return int(self._output_details[0]["shape"][-1])


# ---------------------------------------------------------------------------
# Standalone helper
# ---------------------------------------------------------------------------

def run_inference(
    model_path: Union[str, Path],
    image_source: Union[str, Path, np.ndarray],
    top_k: int = 5,
    num_threads: int = 4,
    class_names: Optional[List[str]] = None,
) -> List[dict]:
    """Convenience function: load model + run inference in one call.

    Args:
        model_path:    Path to .tflite file.
        image_source:  File path or uint8 RGB array.
        top_k:         Number of top predictions.
        num_threads:   CPU inference threads.
        class_names:   Optional label list.

    Returns:
        List of top-k prediction dicts.
    """
    runner = TFLiteInferenceRunner(model_path, num_threads=num_threads, class_names=class_names)
    return runner.predict_image(image_source, top_k=top_k)
