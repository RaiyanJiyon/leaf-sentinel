"""
Adaptive Knowledge Distillation loss.

Extends KnowledgeDistillationLoss by weighting the KL term per sample using
teacher entropy: high-entropy (uncertain) teacher predictions contribute less
to the soft-target loss, while low-entropy (confident) predictions contribute
more.

Per-sample confidence weight:
    lambda_i = 1 - H(t_i) / log(C)

where H(t_i) = -sum_c p_c * log(p_c + eps) is the entropy of the teacher's
softened distribution and C is the number of classes.

Final loss (averaged over batch):
    L = alpha * CE + (1-alpha) * T^2 * mean(lambda_i * KL_i)
"""

import math
import torch
import torch.nn.functional as F
from torch import Tensor

from distillation.distillation_loss import KnowledgeDistillationLoss


class AdaptiveKDLoss(KnowledgeDistillationLoss):
    """Entropy-weighted adaptive knowledge distillation loss."""

    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 0.5,
        num_classes: int = 36,
    ) -> None:
        """
        Args:
            temperature: Softmax temperature for soft targets.
            alpha:       Weight for CE term; (1-alpha) scales the KD term.
            num_classes: Number of output classes (used to normalise entropy).
        """
        super().__init__(temperature=temperature, alpha=alpha)
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.num_classes = num_classes
        # Maximum possible entropy for uniform distribution over C classes.
        self._max_entropy = math.log(num_classes)

    def forward(
        self,
        student_logits: Tensor,
        hard_targets: Tensor,
        teacher_logits: Tensor,
    ) -> Tensor:
        """
        Args:
            student_logits: [B, C] raw logits from student.
            hard_targets:   [B]   ground-truth class indices (long).
            teacher_logits: [B, C] raw logits from teacher.

        Returns:
            Scalar loss tensor.
        """
        ce_loss = F.cross_entropy(student_logits, hard_targets)

        if self.alpha >= 1.0:
            return ce_loss

        T = self.temperature
        t_soft = F.softmax(teacher_logits / T, dim=1)          # [B, C]
        s_log_soft = F.log_softmax(student_logits / T, dim=1)  # [B, C]

        # Per-sample entropy of teacher's soft distribution.
        entropy = -(t_soft * torch.log(t_soft + 1e-8)).sum(dim=1)  # [B]

        # Confidence weight: 1 when teacher is certain, 0 when maximally uncertain.
        lambda_w = 1.0 - entropy / self._max_entropy  # [B], in [0, 1]

        # Per-sample KL divergence.
        # F.kl_div with reduction='none' returns element-wise; sum over class dim.
        kl_per_sample = F.kl_div(s_log_soft, t_soft, reduction="none").sum(dim=1)  # [B]

        weighted_kl = (lambda_w * kl_per_sample).mean()

        return self.alpha * ce_loss + (1.0 - self.alpha) * (T ** 2) * weighted_kl

    def extra_repr(self) -> str:
        return (
            f"temperature={self.temperature}, alpha={self.alpha}, "
            f"num_classes={self.num_classes}"
        )
