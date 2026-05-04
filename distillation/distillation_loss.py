"""
Knowledge Distillation loss combining cross-entropy with KL divergence.

L = alpha * CE(student_logits, hard_labels)
  + (1 - alpha) * T^2 * KL(log_softmax(s/T) || softmax(t/T))

When alpha=1.0: pure CE (KD disabled).
When alpha=0.0: pure KD soft-target loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class KnowledgeDistillationLoss(nn.Module):
    """Standard knowledge distillation loss (Hinton et al., 2015)."""

    def __init__(self, temperature: float = 4.0, alpha: float = 0.5) -> None:
        """
        Args:
            temperature: Softmax temperature for soft targets (T >= 1).
            alpha: Weight for CE loss. (1 - alpha) weights the KL term.
        """
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.temperature = temperature
        self.alpha = alpha

    def forward(
        self,
        student_logits: Tensor,
        hard_targets: Tensor,
        teacher_logits: Tensor,
    ) -> Tensor:
        """
        Args:
            student_logits: [B, C] raw logits from student (requires_grad).
            hard_targets:   [B]   ground-truth class indices (long).
            teacher_logits: [B, C] raw logits from teacher (no_grad).

        Returns:
            Scalar loss tensor.
        """
        ce_loss = F.cross_entropy(student_logits, hard_targets)

        if self.alpha >= 1.0:
            return ce_loss

        T = self.temperature
        # Use log_softmax + kl_div(reduction='batchmean') for numerical stability.
        s_log_soft = F.log_softmax(student_logits / T, dim=1)
        t_soft = F.softmax(teacher_logits / T, dim=1)
        kl_loss = F.kl_div(s_log_soft, t_soft, reduction="batchmean")

        return self.alpha * ce_loss + (1.0 - self.alpha) * (T ** 2) * kl_loss

    def extra_repr(self) -> str:
        return f"temperature={self.temperature}, alpha={self.alpha}"
