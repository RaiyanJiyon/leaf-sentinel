#!/usr/bin/env python3
"""
scripts/visualize_results.py
------------------------------
Generate all Phase 8 figures from saved experiment results.

Reads:
  results/experiment-{1..6}/*/federated_log.csv   — per-round metrics
  results/experiment-{1..6}/*/final_metrics.json  — final scores (exp 1-4)
  results/experiment-{1..6}/all_experiments_summary.json — fallback metrics
  results/domain_gap_analysis.json
  results/local_only_*/per_client_metrics.json
  results/centralized_student_final_*/final_metrics.json

Outputs (saved to --output directory):
  convergence_curves.png
  training_loss_curves.png
  target_f1_comparison.png
  domain_gap.png
  client_accuracy.png
  accuracy_vs_model_size.png
  communication_efficiency.png
  results_table.png

Usage::

    python scripts/visualize_results.py \\
        --results_root ./results/ \\
        --output ./results/figures/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.logging_utils import setup_root_logger
from utils.visualization import (
    plot_accuracy_vs_model_size,
    plot_client_accuracy_timeline,
    plot_communication_efficiency,
    plot_convergence_curves,
    plot_domain_gap_by_crop,
    plot_results_table,
    plot_target_f1_comparison,
    plot_training_loss_curves,
)

logger = logging.getLogger("visualize_results")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STUDENT_SIZE_MB   = 6.22
_TEACHER_SIZE_MB   = 346.0   # ViT-Base approx
_NUM_CLIENTS       = 10

# Canonical experiment order and display names
_EXP_ORDER = [
    "fedavg_iid_nokd",
    "fedavg_noniid_nokd",
    "fedprox_noniid_nokd",
    "fedavg_iid_kd",
    "fedavg_noniid_kd",
    "fedprox_noniid_kd",
]


# ===========================================================================
# Data loaders
# ===========================================================================

def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Could not read CSV %s: %s", path, exc)
        return None


def _load_json(path: Path) -> Optional[dict | list]:
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Could not read JSON %s: %s", path, exc)
        return None


def _find_first(root: Path, pattern: str) -> Optional[Path]:
    matches = sorted(root.rglob(pattern))
    return matches[0] if matches else None


def _get_experiment_metric(exp_dir: Path, key: str) -> Optional[float]:
    """Read a metric from final_metrics.json or all_experiments_summary.json."""
    # Try direct final_metrics.json first
    fm = _find_first(exp_dir, "final_metrics.json")
    if fm:
        d = _load_json(fm)
        if isinstance(d, dict) and key in d:
            return float(d[key])

    # Fallback to all_experiments_summary.json
    summary_path = exp_dir / "all_experiments_summary.json"
    if summary_path.exists():
        d = _load_json(summary_path)
        if isinstance(d, list) and d:
            d = d[0]
        if isinstance(d, dict) and key in d:
            return float(d[key])
    return None


def load_all_experiments(results_root: Path) -> Dict[str, dict]:
    """Load data for all 6 experiments.

    Returns:
        {exp_name: {
            "acc_history":  [float, ...],   # mean_train_acc per round
            "loss_history": [float, ...],   # mean_train_loss per round
            "target_acc":   float | None,
            "target_f1":    float | None,
            "source_acc":   float | None,
            "num_rounds":   int,
        }}
    """
    data: Dict[str, dict] = {}

    for i in range(1, 7):
        exp_dir = results_root / f"experiment-{i}"
        if not exp_dir.exists():
            logger.info("experiment-%d directory not found, skipping", i)
            continue

        csv_path = _find_first(exp_dir, "federated_log.csv")
        df = _load_csv(csv_path) if csv_path else None

        acc_history:  List[float] = []
        loss_history: List[float] = []

        if df is not None:
            acc_history  = df["mean_train_acc"].ffill().tolist()
            loss_history = df["mean_train_loss"].ffill().tolist()

        # Final metrics: prefer the last non-NaN row in CSV, else JSON
        target_acc = _get_experiment_metric(exp_dir, "final_target_acc")
        target_f1  = _get_experiment_metric(exp_dir, "final_target_f1")
        source_acc = _get_experiment_metric(exp_dir, "final_source_acc")
        name       = _get_experiment_name(exp_dir, i)

        data[name] = {
            "acc_history":  acc_history,
            "loss_history": loss_history,
            "target_acc":   target_acc,
            "target_f1":    target_f1,
            "source_acc":   source_acc,
            "num_rounds":   len(acc_history),
        }
        logger.info(
            "Loaded experiment '%s': %d rounds | tgt_f1=%s",
            name, len(acc_history),
            f"{target_f1:.4f}" if target_f1 is not None else "N/A",
        )

    # Sort by canonical order
    ordered: Dict[str, dict] = {}
    for key in _EXP_ORDER:
        if key in data:
            ordered[key] = data[key]
    for key in data:
        if key not in ordered:
            ordered[key] = data[key]
    return ordered


def _get_experiment_name(exp_dir: Path, index: int) -> str:
    """Extract experiment name from summary or directory name."""
    summary = exp_dir / "all_experiments_summary.json"
    if summary.exists():
        d = _load_json(summary)
        if isinstance(d, list) and d:
            d = d[0]
        if isinstance(d, dict) and "name" in d:
            return str(d["name"])

    # Fallback: use subdirectory name
    for sub in exp_dir.iterdir():
        if sub.is_dir():
            return sub.name.split("_2026")[0]

    return f"experiment_{index}"


def load_domain_gap(results_root: Path) -> Optional[dict]:
    path = results_root / "domain_gap_analysis.json"
    if path.exists():
        return _load_json(path)
    return None


def load_local_only(results_root: Path) -> Optional[dict]:
    matches = sorted(results_root.glob("local_only_*/per_client_metrics.json"))
    if matches:
        return _load_json(matches[0])
    return None


def load_centralized(results_root: Path) -> Optional[dict]:
    matches = sorted(results_root.glob("centralized_student_final_*/final_metrics.json"))
    if matches:
        return _load_json(matches[0])
    return None


# ===========================================================================
# Figure generators
# ===========================================================================

def gen_convergence_curves(experiments: Dict[str, dict], output_dir: Path) -> Optional[Path]:
    histories = {
        name: d["acc_history"]
        for name, d in experiments.items()
        if d["acc_history"]
    }
    if not histories:
        logger.warning("No convergence data found; skipping convergence_curves.png")
        return None
    return plot_convergence_curves(
        histories,
        output_dir / "convergence_curves.png",
        title="FL Training Convergence (Source Domain — PlantVillage)",
        ylabel="Mean Client Train Accuracy",
    )


def gen_training_loss_curves(experiments: Dict[str, dict], output_dir: Path) -> Optional[Path]:
    histories = {
        name: d["loss_history"]
        for name, d in experiments.items()
        if d["loss_history"]
    }
    if not histories:
        return None
    return plot_training_loss_curves(histories, output_dir / "training_loss_curves.png")


def gen_target_f1_comparison(
    experiments: Dict[str, dict],
    centralized: Optional[dict],
    local_only:  Optional[dict],
    output_dir:  Path,
) -> Optional[Path]:
    results = []

    # FL experiments
    for name, d in experiments.items():
        if d["target_f1"] is not None:
            results.append({"name": name, "f1": d["target_f1"]})

    # Baselines
    if centralized and "student" in centralized:
        results.append({
            "name": "centralized",
            "f1":   centralized["student"].get("target_acc", 0.0),
        })
    if local_only:
        results.append({
            "name": "local_only",
            "f1":   local_only.get("mean_best_test_acc", 0.0),
        })

    if not results:
        logger.warning("No F1 data found; skipping target_f1_comparison.png")
        return None

    # Sort descending
    results.sort(key=lambda r: r["f1"], reverse=True)
    return plot_target_f1_comparison(results, output_dir / "target_f1_comparison.png")


def gen_domain_gap(domain_gap_data: Optional[dict], output_dir: Path) -> Optional[Path]:
    if not domain_gap_data or "per_method" not in domain_gap_data:
        return None
    return plot_domain_gap_by_crop(
        domain_gap_data["per_method"],
        output_dir / "domain_gap.png",
    )


def gen_client_accuracy(local_only: Optional[dict], output_dir: Path) -> Optional[Path]:
    if not local_only or "per_client" not in local_only:
        return None
    return plot_client_accuracy_timeline(
        local_only["per_client"],
        output_dir / "client_accuracy.png",
    )


def gen_accuracy_vs_model_size(
    experiments: Dict[str, dict],
    centralized: Optional[dict],
    local_only:  Optional[dict],
    output_dir:  Path,
) -> Optional[Path]:
    results = []

    for name, d in experiments.items():
        if d["target_f1"] is not None:
            results.append({
                "name":          name,
                "model_size_mb": _STUDENT_SIZE_MB,
                "target_f1":     d["target_f1"],
                "marker":        "o",
            })

    if centralized and "student" in centralized:
        results.append({
            "name":          "centralized",
            "model_size_mb": _STUDENT_SIZE_MB,
            "target_f1":     centralized["student"].get("target_acc", 0.0),
            "marker":        "D",
        })

    if local_only:
        results.append({
            "name":          "local_only",
            "model_size_mb": _STUDENT_SIZE_MB,
            "target_f1":     local_only.get("mean_best_test_acc", 0.0),
            "marker":        "s",
        })

    if not results:
        return None
    return plot_accuracy_vs_model_size(results, output_dir / "accuracy_vs_model_size.png")


def gen_communication_efficiency(experiments: Dict[str, dict], output_dir: Path) -> Optional[Path]:
    histories = {
        name: d["acc_history"]   # only round count matters
        for name, d in experiments.items()
        if d["acc_history"]
    }
    if not histories:
        return None
    return plot_communication_efficiency(
        histories,
        output_dir / "communication_efficiency.png",
        model_size_mb=_STUDENT_SIZE_MB,
        num_clients=_NUM_CLIENTS,
    )


def gen_results_table(
    experiments: Dict[str, dict],
    centralized: Optional[dict],
    local_only:  Optional[dict],
    output_dir:  Path,
) -> Optional[Path]:
    rows = []
    for name, d in experiments.items():
        rows.append({
            "name":          name,
            "target_f1":     d["target_f1"] or 0.0,
            "source_acc":    d["source_acc"] or 0.0,
            "target_acc":    d["target_acc"] or 0.0,
            "num_rounds":    d["num_rounds"],
            "model_size_mb": _STUDENT_SIZE_MB,
        })

    if centralized and "student" in centralized:
        rows.append({
            "name":          "centralized",
            "target_f1":     centralized["student"].get("target_acc", 0.0),
            "source_acc":    centralized["student"].get("source_val_acc", 0.0),
            "target_acc":    centralized["student"].get("target_acc", 0.0),
            "num_rounds":    centralized["student"].get("epochs", 100),
            "model_size_mb": _STUDENT_SIZE_MB,
        })
    if local_only:
        rows.append({
            "name":          "local_only",
            "target_f1":     local_only.get("mean_best_test_acc", 0.0),
            "source_acc":    0.0,
            "target_acc":    local_only.get("mean_best_test_acc", 0.0),
            "num_rounds":    local_only.get("num_epochs", 50),
            "model_size_mb": _STUDENT_SIZE_MB,
        })

    if not rows:
        return None
    return plot_results_table(rows, output_dir / "results_table.png")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate all Phase 8 visualizations from experiment results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--results_root", default="./results", type=Path,
                   help="Root directory containing experiment-* subdirectories.")
    p.add_argument("--output", default="./results/figures", type=Path,
                   help="Directory to write PNG figures.")
    p.add_argument("--skip", nargs="*", default=[],
                   choices=["convergence", "loss", "f1_bar", "domain_gap",
                             "client_acc", "scatter", "comm", "table"],
                   help="Figures to skip.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    output_dir   = args.output.resolve()
    results_root = args.results_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_root_logger(output_dir, level="INFO")
    logger.info("=" * 60)
    logger.info("Phase 8: Generating visualizations")
    logger.info("  results_root : %s", results_root)
    logger.info("  output       : %s", output_dir)
    logger.info("=" * 60)

    # ── Load all data ──────────────────────────────────────────────────
    experiments = load_all_experiments(results_root)
    domain_gap  = load_domain_gap(results_root)
    local_only  = load_local_only(results_root)
    centralized = load_centralized(results_root)

    logger.info("Experiments loaded: %s", list(experiments.keys()))

    skip = set(args.skip)
    generated = []

    # ── Generate figures ───────────────────────────────────────────────
    if "convergence" not in skip:
        p = gen_convergence_curves(experiments, output_dir)
        if p: generated.append(p)

    if "loss" not in skip:
        p = gen_training_loss_curves(experiments, output_dir)
        if p: generated.append(p)

    if "f1_bar" not in skip:
        p = gen_target_f1_comparison(experiments, centralized, local_only, output_dir)
        if p: generated.append(p)

    if "domain_gap" not in skip:
        p = gen_domain_gap(domain_gap, output_dir)
        if p: generated.append(p)

    if "client_acc" not in skip:
        p = gen_client_accuracy(local_only, output_dir)
        if p: generated.append(p)

    if "scatter" not in skip:
        p = gen_accuracy_vs_model_size(experiments, centralized, local_only, output_dir)
        if p: generated.append(p)

    if "comm" not in skip:
        p = gen_communication_efficiency(experiments, output_dir)
        if p: generated.append(p)

    if "table" not in skip:
        p = gen_results_table(experiments, centralized, local_only, output_dir)
        if p: generated.append(p)

    # ── Summary ────────────────────────────────────────────────────────
    logger.info("\nGenerated %d figures:", len(generated))
    for p in generated:
        logger.info("  %s", p.name)
    logger.info("\nAll figures saved to: %s", output_dir)


if __name__ == "__main__":
    main()
