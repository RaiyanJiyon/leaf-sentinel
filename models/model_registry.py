"""
models/model_registry.py
------------------------
Static metadata registry for all models used in the project.
Query this before instantiation to check expected sizes, params, etc.
"""

from __future__ import annotations

from utils.exceptions import ModelError

MODEL_REGISTRY: dict[str, dict] = {
    "vit_base": {
        "type": "teacher",
        "params_m": 86.4,
        "size_mb_fp32": 329.6,
        "input_size": (224, 224),
        "timm_name": "vit_base_patch16_224",
        "description": "ViT-Base (patch 16, 224x224) — ImageNet-21k pretrained via timm",
    },
    "mobilenetv3_small": {
        "type": "student",
        "params_m": 2.5,
        "size_mb_fp32": 9.6,
        "size_mb_int8": 2.4,
        "input_size": (224, 224),
        "torchvision_name": "mobilenet_v3_small",
        "description": "MobileNetV3-Small — ImageNet-1k pretrained via torchvision",
    },
}


def get_model_info(name: str) -> dict:
    """
    Return registry metadata for a model.

    Args:
        name: Model key (e.g. 'vit_base', 'mobilenetv3_small').

    Returns:
        Metadata dict.

    Raises:
        ModelError: If name is not registered.
    """
    if name not in MODEL_REGISTRY:
        raise ModelError(
            f"Model '{name}' is not in the registry. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name]


def list_supported_models() -> list[str]:
    """Return sorted list of registered model names."""
    return sorted(MODEL_REGISTRY.keys())
