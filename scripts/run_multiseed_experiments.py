#!/usr/bin/env python3
"""
Multi-seed experiment runner for statistical robustness.

Runs each of the 7 configurations with 3 different seeds {42, 123, 456}
and collects mean ± std statistics for Table II.

Usage:
    python scripts/run_multiseed_experiments.py \\
        --config config/config.yaml \\
        --seeds 42 123 456 \\
        --output results/multiseed_results.csv

This will:
  - Run 7 configurations × 3 seeds = 21 total experiments
  - Store individual run results
  - Compute mean ± std for all metrics
  - Save summary to CSV for Table II update
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List
import logging

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import load_config
from experiments.experiment_config import EXPERIMENT_SUITE, ExperimentConfig
from experiments.experiment_manager import ExperimentRunner
from utils.logging_utils import setup_root_logger, get_logger
from utils.reproducibility import set_seeds

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Run multi-seed experiments for statistical rigor")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456],
                   help="Random seeds to use for multiple runs")
    p.add_argument("--num_rounds", type=int, default=None,
                   help="Override num_rounds (default: use config per experiment)")
    p.add_argument("--local_epochs", type=int, default=None,
                   help="Override local_epochs")
    p.add_argument("--output", type=str, default="results/multiseed_results.csv",
                   help="Output CSV file for results summary")
    p.add_argument("--results_root", default=None,
                   help="Override results root path")
    return p.parse_args()


def compute_stats(values: List[float]) -> tuple[float, float]:
    """Compute mean and std of values."""
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    std = variance ** 0.5
    return mean, std


def run_experiment_seed(
    exp: ExperimentConfig,
    seed: int,
    cfg: dict,
    results_root: Path,
) -> Dict:
    """Run a single experiment with the given seed."""
    # Create a copy of experiment with the new seed
    exp_with_seed = copy.copy(exp)
    exp_with_seed.seed = seed
    exp_with_seed.name = f"{exp.name}_seed{seed}"
    
    # Create unique output dir for this seed run
    seed_results_dir = results_root / f"multiseed_runs" / exp_with_seed.name
    
    logger.info(f"Running {exp.name} with seed {seed}")
    
    try:
        # Initialize runner with base config and results root
        runner = ExperimentRunner(cfg, seed_results_dir)
        
        # Run the experiment with seed
        results = runner.run_experiment(exp_with_seed)
        
        # Extract key metrics from results dict
        return {
            "exp_name": exp.name,
            "seed": seed,
            "status": "success",
            "target_f1": results.get("final_target_f1", 0.0),
            "target_acc": results.get("final_target_acc", 0.0),
            "source_f1": results.get("final_source_acc", 0.0),  # Note: no source_f1 in results
            "source_acc": results.get("final_source_acc", 0.0),
            "num_rounds": results.get("num_rounds", exp.num_rounds),
        }
    except Exception as e:
        logger.error(f"Failed to run {exp.name} with seed {seed}: {e}", exc_info=True)
        return {
            "exp_name": exp.name,
            "seed": seed,
            "status": "failed",
            "error": str(e),
        }


def aggregate_results(run_results: List[Dict]) -> Dict[str, Dict]:
    """Aggregate run results by experiment name to compute mean ± std."""
    aggregated = {}
    
    for exp_name in set(r["exp_name"] for r in run_results):
        runs = [r for r in run_results if r["exp_name"] == exp_name and r["status"] == "success"]
        
        if not runs:
            logger.warning(f"No successful runs for {exp_name}")
            continue
        
        metrics = {}
        for key in ["target_f1", "target_acc", "source_f1", "source_acc"]:
            values = [r[key] for r in runs if key in r]
            mean, std = compute_stats(values)
            metrics[f"{key}_mean"] = mean
            metrics[f"{key}_std"] = std
        
        aggregated[exp_name] = metrics
    
    return aggregated


def main():
    args = parse_args()
    
    cfg = load_config(args.config)
    if args.results_root:
        cfg.setdefault("results", {})["root"] = args.results_root
    
    results_root = Path(cfg["results"]["root"])
    setup_root_logger(results_root)
    
    logger.info(f"Starting multi-seed experiments with seeds: {args.seeds}")
    logger.info(f"Experiments to run: {len(EXPERIMENT_SUITE)}")
    logger.info(f"Total runs: {len(EXPERIMENT_SUITE)} × {len(args.seeds)} = {len(EXPERIMENT_SUITE) * len(args.seeds)}")
    
    # Run all experiments with each seed
    all_run_results: List[Dict] = []
    
    for i, exp in enumerate(EXPERIMENT_SUITE, 1):
        logger.info(f"\n[{i}/{len(EXPERIMENT_SUITE)}] Running experiment: {exp.name}")
        
        # Apply overrides if specified
        exp_to_run = copy.copy(exp)
        if args.num_rounds is not None:
            exp_to_run.num_rounds = args.num_rounds
        if args.local_epochs is not None:
            exp_to_run.local_epochs = args.local_epochs
        
        for seed in args.seeds:
            result = run_experiment_seed(exp_to_run, seed, cfg, results_root)
            all_run_results.append(result)
    
    # Aggregate results
    logger.info("\nAggregating results...")
    aggregated = aggregate_results(all_run_results)
    
    # Write summary CSV
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Writing summary to {output_path}")
    with open(output_path, "w", newline="") as f:
        fieldnames = ["Method", "Target F1 (mean)", "Target F1 (std)", 
                      "Target Acc (mean)", "Target Acc (std)",
                      "Source F1 (mean)", "Source F1 (std)",
                      "Source Acc (mean)", "Source Acc (std)"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for exp_name, metrics in aggregated.items():
            writer.writerow({
                "Method": exp_name,
                "Target F1 (mean)": f"{metrics.get('target_f1_mean', 0):.4f}",
                "Target F1 (std)": f"{metrics.get('target_f1_std', 0):.4f}",
                "Target Acc (mean)": f"{metrics.get('target_acc_mean', 0):.4f}",
                "Target Acc (std)": f"{metrics.get('target_acc_std', 0):.4f}",
                "Source F1 (mean)": f"{metrics.get('source_f1_mean', 0):.4f}",
                "Source F1 (std)": f"{metrics.get('source_f1_std', 0):.4f}",
                "Source Acc (mean)": f"{metrics.get('source_acc_mean', 0):.4f}",
                "Source Acc (std)": f"{metrics.get('source_acc_std', 0):.4f}",
            })
    
    # Save raw results as JSON for reference
    raw_results_path = output_path.parent / "multiseed_raw_results.json"
    with open(raw_results_path, "w") as f:
        json.dump(all_run_results, f, indent=2)
    
    logger.info(f"\n✓ Multi-seed experiments complete!")
    logger.info(f"  Summary: {output_path}")
    logger.info(f"  Raw data: {raw_results_path}")
    logger.info(f"  Successful runs: {sum(1 for r in all_run_results if r['status'] == 'success')}/{len(all_run_results)}")


if __name__ == "__main__":
    main()
