"""
models/student_mobilenet.py
---------------------------
MobileNetV3-Small student model loaded via torchvision.

The final linear layer of the classifier is replaced with
nn.Linear(1024, num_classes) to match our class count.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from utils.helpers import count_parameters, model_size_mb

logger = logging.getLogger(__name__)

# Index of the final Linear layer inside MobileNetV3-Small's classifier block
_CLASSIFIER_LAST_IDX = 3
_PENULTIMATE_FEATURES = 1024  # Output of the second-to-last Linear layer


def load_student_mobilenet(
    num_classes: int = 36,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    device: str = "cpu",
) -> nn.Module:
    """
    Load MobileNetV3-Small with a custom output head.

    Args:
        num_classes:      Number of output classes (36 for our setup).
        pretrained:       Whether to initialise with ImageNet-1k weights.
        freeze_backbone:  If True, freeze all parameters except the classifier.
        device:           Target device ('cpu' or 'cuda').

    Returns:
        MobileNetV3-Small model moved to device, in train mode.
    """
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    # Replace the final Linear layer (index 3 inside the classifier Sequential)
    # Original: classifier = Sequential(Linear(576,1024), Hardswish, Dropout, Linear(1024,1000))
    in_features = model.classifier[_CLASSIFIER_LAST_IDX].in_features
    model.classifier[_CLASSIFIER_LAST_IDX] = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        logger.info("Student backbone frozen — only classifier is trainable.")

    model = model.to(device)

    params = count_parameters(model)
    size   = model_size_mb(model)
    logger.info(
        "[Student] MobileNetV3-Small loaded | params=%.1fM | size=%.1f MB | pretrained=%s",
        params / 1e6,
        size,
        pretrained,
    )
    return model
