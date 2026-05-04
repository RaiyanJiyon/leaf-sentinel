"""
models/teacher_vit.py
---------------------
ViT-Base teacher model loaded via timm.

The backbone uses the standard 'vit_base_patch16_224' timm name.
The classification head is replaced with nn.Linear(768, num_classes).
"""

from __future__ import annotations

import logging

import timm
import torch
import torch.nn as nn

from utils.helpers import count_parameters, model_size_mb

logger = logging.getLogger(__name__)

_EMBED_DIM = 768  # ViT-Base hidden dim


def load_teacher_vit(
    num_classes: int = 36,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    device: str = "cpu",
) -> nn.Module:
    """
    Load ViT-Base-patch16-224 with a custom classification head.

    Args:
        num_classes:      Number of output classes (36 for our setup).
        pretrained:       Whether to initialise with ImageNet-21k weights.
        freeze_backbone:  If True, freeze all parameters except the head.
        device:           Target device ('cpu' or 'cuda').

    Returns:
        ViT-Base model moved to device, in train mode.

    Raises:
        RuntimeError: If timm cannot download or instantiate the model.
    """
    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=pretrained,
        num_classes=num_classes,
    )

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "head" not in name:
                param.requires_grad = False
        logger.info("Teacher backbone frozen — only head is trainable.")

    model = model.to(device)

    params = count_parameters(model)
    size   = model_size_mb(model)
    logger.info(
        "[Teacher] ViT-Base loaded | params=%.1fM | size=%.1f MB | pretrained=%s",
        params / 1e6,
        size,
        pretrained,
    )
    return model
