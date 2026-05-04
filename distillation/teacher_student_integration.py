"""
Teacher-student integration wrapper.

Encapsulates the pairing of a frozen/eval teacher with a trainable student and
a knowledge distillation loss function. Ensures the teacher always runs in
inference mode (no gradients, eval batchnorm/dropout).
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Tuple

from distillation.distillation_loss import KnowledgeDistillationLoss


class TeacherStudentPair:
    """Couples a teacher model, a student model, and a KD loss function."""

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        kd_loss_fn: KnowledgeDistillationLoss,
        device: str = "cpu",
    ) -> None:
        """
        Args:
            teacher:    Pre-trained teacher model (will be set to eval mode).
            student:    Trainable student model.
            kd_loss_fn: KnowledgeDistillationLoss (or subclass) instance.
            device:     Device string, e.g. 'cpu' or 'cuda'.
        """
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.kd_loss_fn = kd_loss_fn
        self.device = device

        # Teacher is always frozen and in eval mode.
        self.set_teacher_eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_teacher_eval(self) -> None:
        """Freeze teacher parameters and set to eval mode."""
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)

    def forward(
        self,
        batch_x: Tensor,
        batch_y: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Run a forward pass and compute the KD loss.

        Args:
            batch_x: [B, C, H, W] input images on the correct device.
            batch_y: [B] ground-truth class indices (long).

        Returns:
            Tuple of (student_logits, teacher_logits, loss):
                student_logits: [B, num_classes] — used for accuracy metrics.
                teacher_logits: [B, num_classes] — detached from graph.
                loss:           scalar KD loss (differentiable w.r.t. student).
        """
        # Teacher inference — no gradients.
        with torch.no_grad():
            teacher_logits = self.teacher(batch_x)

        # Student forward — gradients flow.
        student_logits = self.student(batch_x)

        loss = self.kd_loss_fn(student_logits, batch_y, teacher_logits)

        return student_logits, teacher_logits, loss

    def __call__(
        self,
        batch_x: Tensor,
        batch_y: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        return self.forward(batch_x, batch_y)
