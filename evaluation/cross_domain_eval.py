"""
evaluation/cross_domain_eval.py
--------------------------------
Evaluate a model on both source (PlantVillage) and target (PlantDoc) domains.

Usage:
    evaluator = CrossDomainEvaluator(model, source_loader, target_loader, device, class_names)
    results = evaluator.evaluate()

    # Or standalone from a checkpoint path:
    results = CrossDomainEvaluator.evaluate_model(
        checkpoint_path=Path("results/experiment-2/.../checkpoints/best_model.pt"),
        config=cfg,
        output_dir=Path("results/eval_exp2/"),
    )
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.augmentation import AugmentationPipeline
from data.class_mapping import NUM_CLASSES, PLANTVILLAGE_CLASSES
from data.data_splitter import StratifiedSplitter
from data.data_utils import make_dataloader
from data.dataset_loaders import PlantDocDataset, PlantVillageDataset
from evaluation.metrics import compute_all_metrics
from models.model_factory import get_student
from models.model_utils import ModelCheckpoint
from utils.logging_utils import get_logger

logger = get_logger(__name__)


class CrossDomainEvaluator:
    """Evaluate a classification model on source and target domains."""

    def __init__(
        self,
        model: nn.Module,
        source_loader: DataLoader,
        target_loader: DataLoader,
        device: str,
        class_names: list[str],
    ) -> None:
        """
        Args:
            model:         Model to evaluate (already loaded with weights).
            source_loader: DataLoader for PlantVillage (source domain).
            target_loader: DataLoader for PlantDoc (target domain).
            device:        'cpu' or 'cuda'.
            class_names:   List of class name strings (length == num_classes).
        """
        self.model = model
        self.source_loader = source_loader
        self.target_loader = target_loader
        self.device = device
        self.class_names = class_names
        self.num_classes = len(class_names)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self) -> dict:
        """Run inference on both domains and return full metrics.

        Returns:
            Dict with keys:
                source_accuracy, source_macro_f1, source_macro_precision,
                source_macro_recall, source_per_class_f1,
                source_predictions, source_targets,
                target_accuracy, target_macro_f1, target_macro_precision,
                target_macro_recall, target_per_class_f1,
                target_predictions, target_targets,
                domain_gap_accuracy, domain_gap_f1
        """
        logger.info("Evaluating on source domain (PlantVillage)...")
        src_preds, src_targets = self.evaluate_loader(self.source_loader)
        src_metrics = compute_all_metrics(
            src_preds, src_targets, self.num_classes, self.class_names
        )

        logger.info("Evaluating on target domain (PlantDoc)...")
        tgt_preds, tgt_targets = self.evaluate_loader(self.target_loader)
        tgt_metrics = compute_all_metrics(
            tgt_preds, tgt_targets, self.num_classes, self.class_names
        )

        domain_gap_acc = src_metrics["accuracy"] - tgt_metrics["accuracy"]
        domain_gap_f1  = src_metrics["macro_f1"] - tgt_metrics["macro_f1"]

        logger.info(
            "Source → acc=%.4f  macro_f1=%.4f",
            src_metrics["accuracy"], src_metrics["macro_f1"],
        )
        logger.info(
            "Target → acc=%.4f  macro_f1=%.4f  gap_acc=%.4f  gap_f1=%.4f",
            tgt_metrics["accuracy"], tgt_metrics["macro_f1"],
            domain_gap_acc, domain_gap_f1,
        )

        return {
            # Source
            "source_accuracy":         src_metrics["accuracy"],
            "source_macro_f1":         src_metrics["macro_f1"],
            "source_macro_precision":  src_metrics["macro_precision"],
            "source_macro_recall":     src_metrics["macro_recall"],
            "source_per_class_f1":     src_metrics["per_class_f1"],
            "source_per_class_precision": src_metrics["per_class_precision"],
            "source_per_class_recall":    src_metrics["per_class_recall"],
            "source_num_samples":      src_metrics["num_samples"],
            "source_predictions":      src_preds,
            "source_targets":          src_targets,
            # Target
            "target_accuracy":         tgt_metrics["accuracy"],
            "target_macro_f1":         tgt_metrics["macro_f1"],
            "target_macro_precision":  tgt_metrics["macro_precision"],
            "target_macro_recall":     tgt_metrics["macro_recall"],
            "target_per_class_f1":     tgt_metrics["per_class_f1"],
            "target_per_class_precision": tgt_metrics["per_class_precision"],
            "target_per_class_recall":    tgt_metrics["per_class_recall"],
            "target_num_samples":      tgt_metrics["num_samples"],
            "target_predictions":      tgt_preds,
            "target_targets":          tgt_targets,
            # Domain gap
            "domain_gap_accuracy":     round(domain_gap_acc, 6),
            "domain_gap_f1":           round(domain_gap_f1, 6),
        }

    def evaluate_loader(
        self, loader: DataLoader
    ) -> tuple[list[int], list[int]]:
        """Run inference on a DataLoader and return (predictions, targets).

        Args:
            loader: DataLoader to evaluate.

        Returns:
            Tuple of (all_predictions, all_targets) as plain Python int lists.
        """
        self.model.eval()
        model = self.model.to(self.device)

        all_preds: list[int] = []
        all_targets: list[int] = []

        with torch.no_grad():
            for batch in loader:
                # Datasets return (image, label) or (image, label, class_name)
                images = batch[0].to(self.device)
                labels = batch[1]

                logits = model(images)
                preds = logits.argmax(dim=1).cpu().tolist()

                if isinstance(labels, torch.Tensor):
                    labels = labels.tolist()

                all_preds.extend(preds)
                all_targets.extend(labels)

        return all_preds, all_targets

    # ------------------------------------------------------------------
    # Static convenience
    # ------------------------------------------------------------------

    @staticmethod
    def evaluate_model(
        checkpoint_path: Path,
        config: dict,
        output_dir: Path,
        device: Optional[str] = None,
    ) -> dict:
        """Load a student checkpoint and evaluate on both domains.

        Saves to output_dir:
            metrics.json         — all scalar + per-class metrics
            predictions.json     — raw preds/targets for statistical tests
            eval_summary.txt     — human-readable summary

        Args:
            checkpoint_path: Path to .pt checkpoint file.
            config:          Loaded config dict.
            output_dir:      Directory to write evaluation results.
            device:          Override device (defaults to config value).

        Returns:
            Full results dict from CrossDomainEvaluator.evaluate().
        """
        checkpoint_path = Path(checkpoint_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if device is None:
            device = config["environment"].get("device", "cpu")

        student = _load_student_model(checkpoint_path, config, device)
        source_loader, target_loader = _create_evaluation_loaders(config)

        evaluator = CrossDomainEvaluator(
            model=student,
            source_loader=source_loader,
            target_loader=target_loader,
            device=device,
            class_names=PLANTVILLAGE_CLASSES,
        )
        results = evaluator.evaluate()

        _save_metrics(results, output_dir)
        _save_predictions(results, checkpoint_path, output_dir)
        _save_summary(results, checkpoint_path, output_dir)

        return results


# ---------------------------------------------------------------------------
# Helper functions for evaluate_model
# ---------------------------------------------------------------------------

def _load_student_model(checkpoint_path: Path, config: dict, device: str) -> nn.Module:
    """Load student model from checkpoint for inference."""
    logger.info("Loading student model from %s", checkpoint_path)
    student = get_student(config, device=device)
    ModelCheckpoint.load_for_inference(checkpoint_path, student, device=device)
    student.eval()
    return student


def _create_evaluation_loaders(config: dict) -> tuple[DataLoader, DataLoader]:
    """Create source and target data loaders for evaluation."""
    from config.config_loader import get_data_root

    data_cfg = config["data"]
    num_workers = config["environment"].get("num_workers", 2)
    batch_size = config["federated_learning"].get("batch_size", 32)
    seed = config["environment"].get("seed", 42)

    test_tf = AugmentationPipeline.get_test_transforms(data_cfg)

    pv_root = get_data_root(config, "plantvillage")
    items = PlantVillageDataset.scan_directory(pv_root)
    paths = [i[0] for i in items]
    labels = [i[1] for i in items]
    split = StratifiedSplitter.split(
        paths, labels,
        train_ratio=data_cfg["plantvillage_train_ratio"],
        val_ratio=data_cfg["plantvillage_val_ratio"],
        test_ratio=data_cfg["plantvillage_test_ratio"],
        seed=seed,
    )
    source_ds = PlantVillageDataset(pv_root, split.val_indices, test_tf, seed=seed)
    source_loader = make_dataloader(
        source_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, seed=seed,
    )

    pd_root = get_data_root(config, "plantdoc_train")
    target_ds = PlantDocDataset(pd_root, split="test", transform=test_tf, seed=seed)
    target_loader = make_dataloader(
        target_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, seed=seed,
    )

    logger.info(
        "Source samples=%d | Target samples=%d",
        len(source_ds), len(target_ds),
    )

    return source_loader, target_loader


def _save_metrics(results: dict, output_dir: Path) -> None:
    """Save scalar metrics to metrics.json (excluding raw predictions)."""
    metrics_to_save = {
        k: v for k, v in results.items()
        if not k.endswith("_predictions") and not k.endswith("_targets")
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_to_save, f, indent=2)
    logger.info("Metrics saved → %s/metrics.json", output_dir)


def _save_predictions(results: dict, checkpoint_path: Path, output_dir: Path) -> None:
    """Save raw predictions and targets for statistical analysis."""
    predictions_data = {
        "source_predictions": results["source_predictions"],
        "source_targets": results["source_targets"],
        "target_predictions": results["target_predictions"],
        "target_targets": results["target_targets"],
        "checkpoint": str(checkpoint_path),
    }
    with open(output_dir / "predictions.json", "w") as f:
        json.dump(predictions_data, f)
    logger.info("Predictions saved → %s/predictions.json", output_dir)


def _save_summary(results: dict, checkpoint_path: Path, output_dir: Path) -> None:
    """Generate and save human-readable evaluation summary."""
    summary_lines = [
        f"Checkpoint : {checkpoint_path}",
        f"",
        f"Source (PlantVillage val)",
        f"  Accuracy  : {results['source_accuracy']:.4f}",
        f"  Macro F1  : {results['source_macro_f1']:.4f}",
        f"  Samples   : {results['source_num_samples']}",
        f"",
        f"Target (PlantDoc test)",
        f"  Accuracy  : {results['target_accuracy']:.4f}",
        f"  Macro F1  : {results['target_macro_f1']:.4f}",
        f"  Samples   : {results['target_num_samples']}",
        f"",
        f"Domain Gap",
        f"  Δ Accuracy: {results['domain_gap_accuracy']:.4f}",
        f"  Δ F1      : {results['domain_gap_f1']:.4f}",
        f"",
        f"Top-5 target classes by F1:",
    ]

    top5 = sorted(
        results["target_per_class_f1"].items(), key=lambda x: x[1], reverse=True
    )[:5]
    for cls, f1 in top5:
        summary_lines.append(f"  {cls:<50} {f1:.4f}")

    summary_lines.append("")
    summary_lines.append("Bottom-5 target classes by F1:")
    bot5 = sorted(
        results["target_per_class_f1"].items(), key=lambda x: x[1]
    )[:5]
    for cls, f1 in bot5:
        summary_lines.append(f"  {cls:<50} {f1:.4f}")

    with open(output_dir / "eval_summary.txt", "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    logger.info("Summary saved → %s/eval_summary.txt", output_dir)
