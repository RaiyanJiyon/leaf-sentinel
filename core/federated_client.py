"""
Federated Learning client.

Handles local training (with KD and optional FedProx proximal term)
and local evaluation of the student model.
"""

import copy
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data.data_utils import make_dataloader
from distillation.distillation_loss import KnowledgeDistillationLoss
from distillation.adaptive_kd_loss import AdaptiveKDLoss
from utils.helpers import model_size_mb
from utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ClientTrainResult:
    """Outcome of one client's local training."""
    client_id: int
    local_loss: float
    local_accuracy: float
    num_epochs: int
    num_samples: int
    update_size_mb: float
    training_time: float
    model_weights: dict = field(repr=False)


class FederatedClient:
    """Performs local training and evaluation on behalf of a single FL client."""

    def __init__(
        self,
        client_id: int,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        student_model: nn.Module,
        teacher_model: nn.Module,
        config: dict,
        device: str = "cpu",
    ) -> None:
        self.client_id = client_id
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.student = student_model.to(device)
        self.teacher = teacher_model.to(device)
        self.config = config
        self.device = device

        fl_cfg = config["federated_learning"]
        kd_cfg = config["knowledge_distillation"]
        data_cfg = config["data"]

        self.batch_size: int = fl_cfg["batch_size"]
        self.lr: float = fl_cfg["learning_rate"]
        self.momentum: float = fl_cfg.get("momentum", 0.9)
        self.fedprox_mu: float = fl_cfg.get("fedprox_mu", 0.01)

        self.kd_enabled: bool = kd_cfg.get("enabled", True)
        self.num_classes: int = data_cfg.get("num_classes", 36)
        self.seed: int = config.get("environment", {}).get("seed", 42)

        # Build KD loss function.
        temperature = kd_cfg.get("temperature", 4.0)
        alpha = kd_cfg.get("alpha", 0.5)
        adaptive = kd_cfg.get("adaptive", False)

        if adaptive:
            self.kd_loss_fn = AdaptiveKDLoss(
                temperature=temperature, alpha=alpha, num_classes=self.num_classes
            )
        else:
            self.kd_loss_fn = KnowledgeDistillationLoss(
                temperature=temperature, alpha=alpha
            )

        # Teacher is always frozen and in eval mode.
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad_(False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def local_train(
        self,
        global_weights: dict,
        num_epochs: int = 5,
        use_fedprox: bool = False,
    ) -> ClientTrainResult:
        """Load global weights, train locally, and return updated weights.

        Args:
            global_weights: State dict from the server to initialise from.
            num_epochs:     Number of local epochs to run.
            use_fedprox:    If True, add the proximal penalty to the loss.

        Returns:
            ClientTrainResult with updated model weights and metrics.
        """
        t0 = time.time()

        # 1. Initialise from global weights.
        self.student.load_state_dict(copy.deepcopy(global_weights))
        self.student.train()

        # Keep a detached snapshot of global parameters for FedProx.
        if use_fedprox:
            global_params = [
                p.detach().clone() for p in self.student.parameters()
            ]

        # 2. Build data loader.
        loader: DataLoader = make_dataloader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,   # avoid forking issues in nested processes
            seed=self.seed + self.client_id,
        )

        # 3. Optimiser.
        optimizer = torch.optim.SGD(
            self.student.parameters(), lr=self.lr, momentum=self.momentum
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        # 4. Training loop.
        for _epoch in range(num_epochs):
            for batch in loader:
                x, y, _ = batch
                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()

                if self.kd_enabled:
                    with torch.no_grad():
                        t_logits = self.teacher(x)
                    s_logits = self.student(x)
                    loss = self.kd_loss_fn(s_logits, y, t_logits)
                else:
                    s_logits = self.student(x)
                    loss = F.cross_entropy(s_logits, y)

                if use_fedprox:
                    prox = sum(
                        torch.sum((w - w_g) ** 2)
                        for w, w_g in zip(
                            self.student.parameters(), global_params
                        )
                    )
                    loss = loss + (self.fedprox_mu / 2.0) * prox

                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    preds = s_logits.argmax(dim=1)
                    total_correct += (preds == y).sum().item()
                    total_loss += loss.item() * x.size(0)
                    total_samples += x.size(0)

        elapsed = time.time() - t0

        mean_loss = total_loss / max(total_samples, 1)
        accuracy = total_correct / max(total_samples, 1)

        logger.debug(
            "[Client %d] local_train | epochs=%d | samples=%d | "
            "loss=%.4f | acc=%.4f | time=%.1fs",
            self.client_id, num_epochs, total_samples, mean_loss, accuracy, elapsed,
        )

        return ClientTrainResult(
            client_id=self.client_id,
            local_loss=mean_loss,
            local_accuracy=accuracy,
            num_epochs=num_epochs,
            num_samples=total_samples,
            update_size_mb=model_size_mb(self.student),
            training_time=elapsed,
            model_weights=self.get_model_weights(),
        )

    def evaluate_local(self) -> dict:
        """Evaluate the student on the local eval dataset.

        Returns:
            Dict with keys ``'accuracy'`` and ``'loss'``.
        """
        loader: DataLoader = make_dataloader(
            self.eval_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            seed=self.seed,
        )

        self.student.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for batch in loader:
                x, y, _ = batch
                x = x.to(self.device)
                y = y.to(self.device)
                logits = self.student(x)
                loss = F.cross_entropy(logits, y)
                preds = logits.argmax(dim=1)
                total_correct += (preds == y).sum().item()
                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)

        self.student.train()

        return {
            "accuracy": total_correct / max(total_samples, 1),
            "loss": total_loss / max(total_samples, 1),
        }

    def get_model_weights(self) -> dict:
        """Return a deep copy of the student's state_dict."""
        return copy.deepcopy(self.student.state_dict())

    def get_upload_size_mb(self) -> float:
        """Return estimated model upload size in MB (params × 4 bytes)."""
        return model_size_mb(self.student)
