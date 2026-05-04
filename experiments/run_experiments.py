"""
Batch experiment entry point.

Runs all experiments in EXPERIMENT_SUITE (or a single named one) using
ExperimentRunner.

Usage:
    # Run all 6 experiments
    python experiments/run_experiments.py --config config/config.yaml --suite all

    # Run a single experiment
    python experiments/run_experiments.py \\
        --config config/config.yaml \\
        --experiment fedprox_noniid_kd

    # Override rounds for a quick test pass
    python experiments/run_experiments.py \\
        --config config/config.yaml \\
        --suite all \\
        --num_rounds 5 \\
        --local_epochs 1
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import load_config
from experiments.experiment_config import (
    EXPERIMENT_SUITE,
    ExperimentConfig,
    get_experiment,
)
from experiments.experiment_manager import ExperimentRunner
from utils.logging_utils import get_logger, setup_root_logger
from utils.reproducibility import set_seeds

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Run FL experiment suite")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--suite", choices=["all"], default=None,
                   help="Run the full 6-experiment suite.")
    p.add_argument("--experiment", default=None,
                   help="Name of a single experiment to run (from EXPERIMENT_SUITE).")
    p.add_argument("--num_rounds", type=int, default=None,
                   help="Override num_rounds for all selected experiments.")
    p.add_argument("--local_epochs", type=int, default=None,
                   help="Override local_epochs for all selected experiments.")
    p.add_argument("--results_root", default=None,
                   help="Override results root path from config.")
    p.add_argument("--list", action="store_true",
                   help="List available experiment names and exit.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list:
        print("Available experiments:")
        for exp in EXPERIMENT_SUITE:
            print(f"  {exp.name:<30}  algo={exp.algorithm}  iid={exp.iid_mode}  kd={exp.use_kd}")
        return

    if args.suite is None and args.experiment is None:
        print("Error: specify --suite all or --experiment <name>. Use --list to see options.")
        sys.exit(1)

    cfg = load_config(args.config)
    if args.results_root:
        cfg.setdefault("results", {})["root"] = args.results_root

    results_root = Path(cfg["results"]["root"])
    setup_root_logger(results_root)

    seed = cfg.get("environment", {}).get("seed", 42)
    set_seeds(seed)

    # Collect experiments to run.
    if args.suite == "all":
        experiments: list[ExperimentConfig] = list(EXPERIMENT_SUITE)
    else:
        experiments = [get_experiment(args.experiment)]

    # Apply global round/epoch overrides.
    if args.num_rounds is not None or args.local_epochs is not None:
        patched = []
        for exp in experiments:
            exp = copy.copy(exp)
            if args.num_rounds    is not None: exp.num_rounds    = args.num_rounds
            if args.local_epochs  is not None: exp.local_epochs  = args.local_epochs
            patched.append(exp)
        experiments = patched

    logger.info(
        "Running %d experiment(s) | results_root=%s",
        len(experiments), results_root,
    )

    runner = ExperimentRunner(base_config=cfg, results_root=results_root)
    runner.run_batch(experiments)


if __name__ == "__main__":
    main()
