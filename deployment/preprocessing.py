"""
deployment/preprocessing.py
-----------------------------
Image preprocessing helpers for TFLite inference.

TFLite models (after ONNX → onnx2tf conversion) expect inputs in
NHWC format: (batch, height, width, channels) as float32 numpy arrays
normalised to ImageNet statistics.

PyTorch convention  : (1, 3, 224, 224)  NCHW  float32
TFLite convention   : (1, 224, 224, 3)  NHWC  float32

onnx2tf automatically inserts the NCHW→NHWC transpose, so we feed
the input as NHWC here (matching the TFLite model's input tensor).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

# ImageNet normalisation constants (same as torchvision transforms)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_IMAGE_SIZE = 224


def preprocess_image(
    source: Union[str, Path, "np.ndarray"],
    image_size: int = _IMAGE_SIZE,
) -> np.ndarray:
    """Load and preprocess a single image for TFLite inference.

    Applies the same pipeline as `AugmentationPipeline.get_test_transforms()`:
    resize → centre-crop → normalise → reorder to NHWC.

    Args:
        source:     File path to a JPEG/PNG image, or an already-decoded
                    uint8 numpy array of shape (H, W, 3) in RGB order.
        image_size: Target square size (default 224).

    Returns:
        Float32 numpy array of shape (1, H, W, 3) ready for
        `tf.lite.Interpreter.invoke()`.

    Raises:
        ImportError:  If Pillow is not installed.
        ValueError:   If the source array has an unexpected shape.
    """
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required for image loading. pip install Pillow") from exc

    if isinstance(source, (str, Path)):
        img = Image.open(str(source)).convert("RGB")
    elif isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError(
                f"Expected uint8 numpy array of shape (H, W, 3), got {source.shape}"
            )
        img = Image.fromarray(source.astype(np.uint8))
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    # Resize shorter edge to image_size + 1 extra pixels, then centre-crop.
    resize_to = int(image_size * 256 / 224)  # ~256 for image_size=224
    img = img.resize((resize_to, resize_to), Image.BILINEAR)

    # Centre crop to image_size × image_size.
    left   = (resize_to - image_size) // 2
    upper  = (resize_to - image_size) // 2
    right  = left  + image_size
    lower  = upper + image_size
    img    = img.crop((left, upper, right, lower))

    # Convert to float32 numpy and normalise.
    arr = np.array(img, dtype=np.float32) / 255.0           # (H, W, 3) in [0,1]
    arr = (arr - _MEAN) / _STD                               # ImageNet normalise

    return arr[np.newaxis, ...]                              # (1, H, W, 3)


def postprocess_output(
    output: np.ndarray,
    top_k: int = 5,
    class_names: Optional[List[str]] = None,
) -> List[dict]:
    """Convert raw TFLite logits to ranked predictions.

    Args:
        output:       Raw logit array of shape (1, num_classes) or
                      (num_classes,).
        top_k:        Number of top predictions to return.
        class_names:  Optional list mapping index → human-readable class name.

    Returns:
        List of dicts (sorted by confidence descending), each with:
            "class_index": int
            "class_name":  str  (or "class_{i}" if class_names not given)
            "confidence":  float in [0, 1]  (softmax probability)
    """
    logits = np.asarray(output).squeeze()                    # (num_classes,)
    # Numerical-stable softmax.
    logits -= logits.max()
    exp   = np.exp(logits)
    probs = exp / exp.sum()

    top_indices = np.argsort(probs)[::-1][:top_k]

    predictions = []
    for idx in top_indices:
        name = (
            class_names[idx]
            if class_names is not None and idx < len(class_names)
            else f"class_{idx}"
        )
        predictions.append({
            "class_index": int(idx),
            "class_name":  name,
            "confidence":  float(probs[idx]),
        })
    return predictions


def preprocess_batch(
    sources: List[Union[str, Path, "np.ndarray"]],
    image_size: int = _IMAGE_SIZE,
) -> np.ndarray:
    """Preprocess multiple images into a single NHWC batch.

    Args:
        sources:    List of file paths or uint8 RGB arrays.
        image_size: Target square size.

    Returns:
        Float32 numpy array of shape (N, H, W, 3).
    """
    batch = [preprocess_image(src, image_size) for src in sources]   # list of (1,H,W,3)
    return np.concatenate(batch, axis=0)                              # (N, H, W, 3)
