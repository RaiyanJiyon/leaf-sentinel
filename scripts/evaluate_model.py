"""
scripts/evaluate_model.py
--------------------------
CLI: evaluate a saved student checkpoint on both PlantVillage (val) and
PlantDoc (test) domains, generate confusion matrices, and save all results.

Usage:
    python scripts/evaluate_model.py \
        --checkpoint results/experiment-2/fedavg_noniid_nokd_.../checkpoints/best_model.pt \
        --config config/config.yaml \
        --output results/eval_exp2/ \
        [--device cpu|cuda] \
        [--batch-size 64]

Outputs in --output directory:
    metrics.json            — scalar + per-class metrics (JSON)
    predictions.json        — raw predictions/targets (for statistical tests)
    eval_summary.txt        — human-readable summary
    source_confusion_matrix.png
    source_confusion_report.json
    target_confusion_matrix.png
    target_confusion_report.json
    per_crop_summary.json   — target F1 aggregated per crop
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when called as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json

from config.config_loader import load_config
from data.class_mapping import NUM_CLASSES, PLANTVILLAGE_CLASSES
from evaluation.analysis_utils import CLASS_TO_CROP, compute_per_crop_summary
from evaluation.confusion_matrix import (
    compute_confusion_matrix,
    save_confusion_matrix_report,
)
from evaluation.cross_domain_eval import CrossDomainEvaluator
from utils.logging_utils import setup_root_logger, get_logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a student checkpoint on source + target domains."
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Path to the .pt checkpoint file (best_model.pt or similar).",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config/config.yaml"),
        help="Path to config.yaml (default: config/config.yaml).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Directory to write evaluation results.",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Override device (cpu|cuda). Defaults to config value.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch size for inference. Defaults to config value.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # ── Setup ─────────────────────────────────────────────────────────────────
    args.output.mkdir(parents=True, exist_ok=True)
    setup_root_logger(log_dir=args.output, level="INFO")
    logger = get_logger(__name__)

    logger.info("Loading config from %s", args.config)
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.device is not None:
        cfg["environment"]["device"] = args.device
    if args.batch_size is not None:
        cfg["federated_learning"]["batch_size"] = args.batch_size

    device = cfg["environment"].get("device", "cpu")
    logger.info("Using device: %s", device)
    logger.info("Checkpoint: %s", args.checkpoint)
    logger.info("Output dir: %s", args.output)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results = CrossDomainEvaluator.evaluate_model(
        checkpoint_path=args.checkpoint,
        config=cfg,
        output_dir=args.output,
        device=device,
    )

    # ── Confusion matrices ────────────────────────────────────────────────────
    logger.info("Computing source confusion matrix...")
    src_cm = compute_confusion_matrix(
        results["source_predictions"],
        results["source_targets"],
        num_classes=NUM_CLASSES,
    )
    save_confusion_matrix_report(
        src_cm,
        class_names=PLANTVILLAGE_CLASSES,
        output_dir=args.output,
        prefix="source_",
        title="Source Domain (PlantVillage val) — Confusion Matrix",
        figsize=(24, 20),
    )

    logger.info("Computing target confusion matrix...")
    tgt_cm = compute_confusion_matrix(
        results["target_predictions"],
        results["target_targets"],
        num_classes=NUM_CLASSES,
    )
    save_confusion_matrix_report(
        tgt_cm,
        class_names=PLANTVILLAGE_CLASSES,
        output_dir=args.output,
        prefix="target_",
        title="Target Domain (PlantDoc test) — Confusion Matrix",
        figsize=(24, 20),
    )

    # ── Per-crop summary (target domain) ──────────────────────────────────────
    logger.info("Computing per-crop summary...")
    per_crop = compute_per_crop_summary(
        results["target_per_class_f1"],
        class_to_crop=CLASS_TO_CROP,
    )
    with open(args.output / "per_crop_summary.json", "w") as f:
        json.dump(per_crop, f, indent=2)
    logger.info("Per-crop summary saved → %s/per_crop_summary.json", args.output)

    # ── Print summary to stdout ───────────────────────────────────────────────
    _print_summary(results, per_crop)


def _print_summary(results: dict, per_crop: dict) -> None:
    """Print a concise evaluation summary to stdout."""
    sep = "─" * 60
    print(f"\n{sep}")
    print("EVALUATION RESULTS")
    print(sep)
    print(f"Source (PlantVillage val):")
    print(f"  Accuracy   : {results['source_accuracy']:.4f} ({results['source_accuracy']*100:.2f}%)")
    print(f"  Macro F1   : {results['source_macro_f1']:.4f}")
    print(f"  Samples    : {results['source_num_samples']}")
    print(f"\nTarget (PlantDoc test):")
    print(f"  Accuracy   : {results['target_accuracy']:.4f} ({results['target_accuracy']*100:.2f}%)")
    print(f"  Macro F1   : {results['target_macro_f1']:.4f}")
    print(f"  Samples    : {results['target_num_samples']}")
    print(f"\nDomain Gap:")
    print(f"  Δ Accuracy : {results['domain_gap_accuracy']:.4f}")
    print(f"  Δ F1       : {results['domain_gap_f1']:.4f}")
    print(f"\nTop-5 crops by target F1:")
    for crop, info in list(per_crop.items())[:5]:
        print(f"  {crop:<20} mean_f1={info['mean_f1']:.4f}")
    print(sep)


if __name__ == "__main__":
    main()
