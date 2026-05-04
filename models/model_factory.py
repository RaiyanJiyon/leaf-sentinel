"""
models/model_factory.py
-----------------------
Factory functions to create teacher / student models from config.yaml.

Usage:
    cfg = load_config('config/config.yaml')
    teacher, student = get_teacher_and_student(cfg, device='cpu')
"""

from __future__ import annotations

import torch.nn as nn

from models.teacher_vit import load_teacher_vit
from models.student_mobilenet import load_student_mobilenet
from utils.exceptions import ModelError

# ── Registry of supported models ─────────────────────────────────────────────
SUPPORTED_TEACHERS: dict[str, callable] = {
    "vit_base": load_teacher_vit,
}

SUPPORTED_STUDENTS: dict[str, callable] = {
    "mobilenetv3_small": load_student_mobilenet,
}


# ── Public factory functions ──────────────────────────────────────────────────

def get_teacher(cfg: dict, device: str = "cpu") -> nn.Module:
    """
    Instantiate the teacher model from config.

    Args:
        cfg:    Full config dict (from load_config).
        device: Target device string ('cpu' or 'cuda').

    Returns:
        Teacher nn.Module moved to device.

    Raises:
        ModelError: If the teacher name is not in SUPPORTED_TEACHERS.
    """
    teacher_cfg = cfg["models"]["teacher"]
    name = teacher_cfg["name"]

    if name not in SUPPORTED_TEACHERS:
        raise ModelError(
            f"Unsupported teacher model '{name}'. "
            f"Available: {list(SUPPORTED_TEACHERS.keys())}"
        )

    return SUPPORTED_TEACHERS[name](
        num_classes=teacher_cfg["num_classes"],
        pretrained=teacher_cfg["pretrained"],
        freeze_backbone=teacher_cfg["freeze_backbone"],
        device=device,
    )


def get_student(cfg: dict, device: str = "cpu") -> nn.Module:
    """
    Instantiate the student model from config.

    Args:
        cfg:    Full config dict (from load_config).
        device: Target device string ('cpu' or 'cuda').

    Returns:
        Student nn.Module moved to device.

    Raises:
        ModelError: If the student name is not in SUPPORTED_STUDENTS.
    """
    student_cfg = cfg["models"]["student"]
    name = student_cfg["name"]

    if name not in SUPPORTED_STUDENTS:
        raise ModelError(
            f"Unsupported student model '{name}'. "
            f"Available: {list(SUPPORTED_STUDENTS.keys())}"
        )

    return SUPPORTED_STUDENTS[name](
        num_classes=student_cfg["num_classes"],
        pretrained=student_cfg["pretrained"],
        freeze_backbone=student_cfg["freeze_backbone"],
        device=device,
    )


def get_teacher_and_student(
    cfg: dict, device: str = "cpu"
) -> tuple[nn.Module, nn.Module]:
    """
    Convenience wrapper: load both teacher and student.

    Args:
        cfg:    Full config dict.
        device: Target device string.

    Returns:
        (teacher, student) tuple.
    """
    teacher = get_teacher(cfg, device)
    student = get_student(cfg, device)
    return teacher, student
