"""
Federated Learning multi-round orchestration.

FederatedTrainer runs the full FL loop: broadcast → local train → aggregate →
evaluate → log. The module also exposes build_trainer_from_config(), a single
entry-point that builds all components from a config dict.
"""

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from config.config_loader import get_data_root
from core.aggregation_strategies import fedavg_aggregate
from core.communication_tracker import CommunicationTracker
from core.federated_client import FederatedClient
from core.federated_server import FedAvgServer, FedProxServer, FederatedServer
from data.augmentation import AugmentationPipeline
from data.class_mapping import NUM_CLASSES
from data.data_splitter import ClientDistribution, NonIIDSplitter, StratifiedSplitter
from data.data_utils import make_dataloader
from data.dataset_loaders import PlantDocDataset, PlantVillageDataset
from models.model_factory import get_teacher_and_student
from utils.helpers import model_size_mb
from utils.logging_utils import get_logger
from utils.reproducibility import set_seeds
from utils.results_manager import append_csv_row

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class FederatedTrainConfig:
    algorithm: str            # 'fedavg' | 'fedprox'
    num_rounds: int           # e.g. 100
    num_clients: int          # e.g. 10
    local_epochs: int         # e.g. 5
    batch_size: int           # e.g. 32
    learning_rate: float      # e.g. 0.01
    use_kd: bool
    iid_mode: bool
    seed: int
    val_every_n_rounds: int   # e.g. 5

    @staticmethod
    def from_config(cfg: dict) -> "FederatedTrainConfig":
        fl = cfg["federated_learning"]
        kd = cfg["knowledge_distillation"]
        return FederatedTrainConfig(
            algorithm=fl["algorithm"],
            num_rounds=fl["num_rounds"],
            num_clients=fl["num_clients"],
            local_epochs=fl["local_epochs"],
            batch_size=fl["batch_size"],
            learning_rate=fl["learning_rate"],
            use_kd=kd.get("enabled", True),
            iid_mode=fl.get("iid_mode", False),
            seed=cfg.get("environment", {}).get("seed", 42),
            val_every_n_rounds=fl.get("val_every_n_rounds", 5),
        )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class FederatedTrainer:
    """Orchestrates multi-round federated learning."""

    def __init__(
        self,
        config: FederatedTrainConfig,
        server: FederatedServer,
        clients: List[FederatedClient],
        target_val_loader: DataLoader,
        source_val_loader: DataLoader,
        results_dir: Path,
        comm_tracker: CommunicationTracker,
    ) -> None:
        self.config = config
        self.server = server
        self.clients = clients
        self.target_val_loader = target_val_loader
        self.source_val_loader = source_val_loader
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.comm_tracker = comm_tracker

        self._log_path = self.results_dir / "federated_log.csv"
        self._best_target_acc: float = 0.0
        self._history: Dict[str, List] = {
            "round": [],
            "mean_train_loss": [],
            "mean_train_acc": [],
            "target_acc": [],
            "target_f1": [],
            "source_acc": [],
        }

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Execute all training rounds and return the history dict."""
        cfg = self.config
        use_fedprox = cfg.algorithm == "fedprox"

        logger.info(
            "[FL] Starting | algo=%s | rounds=%d | clients=%d | local_epochs=%d",
            cfg.algorithm, cfg.num_rounds, cfg.num_clients, cfg.local_epochs,
        )

        for round_num in range(cfg.num_rounds):
            round_t0 = time.time()

            # 1. Select clients.
            client_ids = self.server.select_clients(round_num)

            # 2. Broadcast global weights.
            global_weights = self.server.broadcast()

            # 3. Local training.
            client_results = []
            for cid in client_ids:
                result = self.clients[cid].local_train(
                    global_weights,
                    num_epochs=cfg.local_epochs,
                    use_fedprox=use_fedprox,
                )
                client_results.append(result)

            # 4. Aggregate.
            self.server.aggregate(
                [r.model_weights for r in client_results],
                [r.num_samples for r in client_results],
            )

            # 5. Communication tracking.
            self.comm_tracker.log_round(round_num, client_ids)

            # 6. Evaluation every N rounds (and on the last round).
            eval_metrics: Dict[str, float] = {}
            is_last = round_num == cfg.num_rounds - 1
            if (round_num + 1) % cfg.val_every_n_rounds == 0 or is_last:
                eval_metrics = self.evaluate()
                target_acc = eval_metrics.get("target_acc", 0.0)
                if target_acc > self._best_target_acc:
                    self._best_target_acc = target_acc
                    self.save_checkpoint("best_model")

            # 7. Log round.
            mean_loss = sum(r.local_loss for r in client_results) / len(client_results)
            mean_acc = sum(r.local_accuracy for r in client_results) / len(client_results)
            self._log_round(round_num, mean_loss, mean_acc, eval_metrics)

            elapsed = time.time() - round_t0
            logger.info(
                "[FL] Round %d/%d | loss=%.4f | acc=%.4f | time=%.1fs",
                round_num + 1, cfg.num_rounds, mean_loss, mean_acc, elapsed,
            )

        # Save latest checkpoint and communication summary.
        self.save_checkpoint("final_model")
        summary = self.comm_tracker.get_summary()
        logger.info("[FL] Comm summary: %s", summary)

        return self._history

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self) -> Dict[str, float]:
        """Evaluate global model on both source and target val loaders.

        Returns:
            Dict with keys: source_acc, target_acc, source_f1, target_f1.
        """
        model = self.server.global_model
        model.eval()
        device = next(model.parameters()).device
        results = {}

        for split_name, loader in [
            ("source", self.source_val_loader),
            ("target", self.target_val_loader),
        ]:
            if loader is None:
                results[f"{split_name}_acc"] = 0.0
                results[f"{split_name}_f1"] = 0.0
                continue

            all_preds: List[int] = []
            all_labels: List[int] = []

            with torch.no_grad():
                for batch in loader:
                    x, y, _ = batch
                    x = x.to(device)
                    logits = model(x)
                    preds = logits.argmax(dim=1)
                    all_preds.extend(preds.tolist())
                    all_labels.extend(y.tolist())

            correct = sum(p == l for p, l in zip(all_preds, all_labels))
            acc = correct / max(len(all_labels), 1)
            f1 = _macro_f1(all_preds, all_labels, NUM_CLASSES)

            results[f"{split_name}_acc"] = acc
            results[f"{split_name}_f1"] = f1

        model.train()
        logger.debug(
            "[FL] Eval | source_acc=%.4f | target_acc=%.4f",
            results.get("source_acc", 0.0),
            results.get("target_acc", 0.0),
        )
        return results

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, name: str) -> None:
        """Save global model state_dict under results_dir/checkpoints/."""
        ckpt_dir = self.results_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"{name}.pt"
        torch.save(self.server.global_model.state_dict(), path)
        logger.debug("[FL] Saved checkpoint: %s", path)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_round(
        self,
        round_num: int,
        mean_loss: float,
        mean_acc: float,
        eval_metrics: dict,
    ) -> None:
        row = {
            "round": round_num,
            "mean_train_loss": round(mean_loss, 6),
            "mean_train_acc": round(mean_acc, 6),
            "target_acc": round(eval_metrics.get("target_acc", float("nan")), 6),
            "target_f1": round(eval_metrics.get("target_f1", float("nan")), 6),
            "source_acc": round(eval_metrics.get("source_acc", float("nan")), 6),
        }
        append_csv_row(self._log_path, row)
        # Update history.
        for k, v in row.items():
            self._history[k].append(v)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_trainer_from_config(cfg: dict, results_dir: Path) -> "FederatedTrainer":
    """Build a ready-to-run FederatedTrainer from a config dict.

    Args:
        cfg:         Full project config dict (from load_config).
        results_dir: Directory for logs and checkpoints.

    Returns:
        Configured FederatedTrainer ready to call .run() on.
    """
    set_seeds(cfg.get("environment", {}).get("seed", 42))
    train_cfg = FederatedTrainConfig.from_config(cfg)
    device = cfg.get("environment", {}).get("device", "cpu")

    teacher, student = _load_teacher_and_student_models(cfg, device)
    source_val_loader, target_val_loader = _create_validation_loaders(cfg, train_cfg)
    clients = _create_federated_clients(cfg, train_cfg, student, teacher, device)
    server = _create_federated_server(train_cfg, student, device, cfg)
    comm_tracker = _create_communication_tracker(train_cfg.num_clients, student)

    logger.info(
        "[FL] Trainer built | algo=%s | clients=%d | upload_size=%.2fMB",
        train_cfg.algorithm, train_cfg.num_clients, model_size_mb(student),
    )

    return FederatedTrainer(
        config=train_cfg,
        server=server,
        clients=clients,
        target_val_loader=target_val_loader,
        source_val_loader=source_val_loader,
        results_dir=results_dir,
        comm_tracker=comm_tracker,
    )


def _load_teacher_and_student_models(cfg: dict, device: str):
    """Load and configure teacher (frozen) and student models."""
    teacher, student = get_teacher_and_student(cfg, device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, student


def _create_validation_loaders(cfg: dict, train_cfg: FederatedTrainConfig):
    """Create validation data loaders for source and target domains."""
    data_cfg = cfg["data"]
    fl_cfg = cfg["federated_learning"]
    test_transform = AugmentationPipeline.from_config(data_cfg, "test")

    pv_root = get_data_root(cfg, "plantvillage")
    all_items = PlantVillageDataset.scan_directory(pv_root)
    all_paths = [item[0] for item in all_items]
    all_labels = [item[1] for item in all_items]

    train_ratio = data_cfg.get("plantvillage_train_ratio", 0.6)
    val_ratio = data_cfg.get("plantvillage_val_ratio", 0.2)
    test_ratio = data_cfg.get("plantvillage_test_ratio", 0.2)

    split = StratifiedSplitter.split(
        all_paths, all_labels,
        train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio,
        seed=train_cfg.seed,
    )

    pv_source_val = PlantVillageDataset(
        pv_root, split_indices=split.val_indices,
        transform=test_transform, seed=train_cfg.seed,
    )
    source_val_loader = make_dataloader(
        pv_source_val, batch_size=fl_cfg["batch_size"],
        shuffle=False, num_workers=0, seed=train_cfg.seed,
    )

    pd_root = get_data_root(cfg, "plantdoc_train")
    pd_val = PlantDocDataset(
        pd_root, split="train",
        transform=test_transform, seed=train_cfg.seed,
    )
    target_val_loader = make_dataloader(
        pd_val, batch_size=fl_cfg["batch_size"],
        shuffle=False, num_workers=0, seed=train_cfg.seed,
    )

    return source_val_loader, target_val_loader


def _create_federated_clients(
    cfg: dict,
    train_cfg: FederatedTrainConfig,
    student,
    teacher,
    device: str,
):
    """Initialize federated clients with their training data splits."""
    data_cfg = cfg["data"]
    fl_cfg = cfg["federated_learning"]
    pv_root = get_data_root(cfg, "plantvillage")

    train_transform = AugmentationPipeline.from_config(data_cfg, "train")
    test_transform = AugmentationPipeline.from_config(data_cfg, "test")

    all_items = PlantVillageDataset.scan_directory(pv_root)
    all_paths = [item[0] for item in all_items]
    all_labels = [item[1] for item in all_items]

    train_ratio = data_cfg.get("plantvillage_train_ratio", 0.6)
    val_ratio = data_cfg.get("plantvillage_val_ratio", 0.2)
    test_ratio = data_cfg.get("plantvillage_test_ratio", 0.2)

    split = StratifiedSplitter.split(
        all_paths, all_labels,
        train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio,
        seed=train_cfg.seed,
    )

    train_global_indices = split.train_indices
    train_paths = [all_paths[i] for i in train_global_indices]
    train_labels = [all_labels[i] for i in train_global_indices]

    alpha = fl_cfg.get("non_iid_alpha", 0.1)
    if train_cfg.iid_mode:
        client_dists_local = NonIIDSplitter.split_iid(
            train_paths, train_labels,
            num_clients=train_cfg.num_clients,
            seed=train_cfg.seed,
        )
    else:
        client_dists_local = NonIIDSplitter.split_dirichlet(
            train_paths, train_labels,
            num_clients=train_cfg.num_clients,
            alpha=alpha,
            seed=train_cfg.seed,
        )

    client_dists = []
    for dist in client_dists_local:
        global_image_indices = [train_global_indices[li] for li in dist.image_indices]
        client_dists.append(ClientDistribution(
            client_id=dist.client_id,
            image_indices=global_image_indices,
            class_distribution=dist.class_distribution,
        ))

    clients: List[FederatedClient] = []
    for dist in client_dists:
        indices = list(dist.image_indices)
        n_eval = max(8, int(len(indices) * 0.1))
        train_idx = indices[n_eval:]
        eval_idx = indices[:n_eval]

        client_train_ds = PlantVillageDataset(
            pv_root, split_indices=train_idx,
            transform=train_transform, seed=train_cfg.seed,
        )
        client_eval_ds = PlantVillageDataset(
            pv_root, split_indices=eval_idx,
            transform=test_transform, seed=train_cfg.seed,
        )

        client = FederatedClient(
            client_id=dist.client_id,
            train_dataset=client_train_ds,
            eval_dataset=client_eval_ds,
            student_model=copy.deepcopy(student),
            teacher_model=teacher,
            config=cfg,
            device=device,
        )
        clients.append(client)

    return clients


def _create_federated_server(
    train_cfg: FederatedTrainConfig,
    student,
    device: str,
    cfg: dict,
):
    """Initialize federated server (FedAvg or FedProx)."""
    fl_cfg = cfg["federated_learning"]

    if train_cfg.algorithm == "fedprox":
        return FedProxServer(
            global_model=copy.deepcopy(student),
            num_clients=train_cfg.num_clients,
            device=device,
            mu=fl_cfg.get("fedprox_mu", 0.01),
        )
    else:
        return FedAvgServer(
            global_model=copy.deepcopy(student),
            num_clients=train_cfg.num_clients,
            device=device,
        )


def _create_communication_tracker(num_clients: int, model) -> CommunicationTracker:
    """Initialize communication tracker with model size."""
    upload_size = model_size_mb(model)
    return CommunicationTracker(num_clients=num_clients, model_size_mb=upload_size)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _macro_f1(preds: list, labels: list, num_classes: int) -> float:
    """Compute macro-averaged F1 score without sklearn."""
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes

    for p, l in zip(preds, labels):
        if p == l:
            tp[l] += 1
        else:
            fp[p] += 1
            fn[l] += 1

    f1s = []
    for c in range(num_classes):
        precision = tp[c] / max(tp[c] + fp[c], 1)
        recall = tp[c] / max(tp[c] + fn[c], 1)
        denom = precision + recall
        f1s.append(2 * precision * recall / denom if denom > 0 else 0.0)

    return sum(f1s) / num_classes
