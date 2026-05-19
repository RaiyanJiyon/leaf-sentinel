"""
scripts/run_statistical_tests.py
----------------------------------
Run pairwise statistical significance tests (paired t-test + McNemar's test)
across all main FL experiments on both source and target domains.

Reads:   results/{centralized,experiment-1..6}/eval_full/predictions.json
Writes:  results/statistical_tests_target.csv
         results/statistical_tests_source.csv
         results/statistical_tests_summary.txt

Usage:
    python scripts/run_statistical_tests.py [--results-root ./results/] [--alpha 0.05]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from evaluation.statistical_analysis import compare_methods
from utils.logging_utils import get_logger, setup_root_logger


# Ordered list of (display_name, predictions_json_relative_path)
_EXPERIMENTS = [
    ("Centralized (no FL)",       "centralized/eval_full/predictions.json"),
    ("FedAvg IID (no KD)",        "experiment-1/eval_full/predictions.json"),
    ("FedAvg non-IID (no KD)",    "experiment-2/eval_full/predictions.json"),
    ("FedProx non-IID (no KD)",   "experiment-3/eval_full/predictions.json"),
    ("FedAvg IID + KD",           "experiment-4/eval_full/predictions.json"),
    ("FedAvg non-IID + KD",       "experiment-5/eval_full/predictions.json"),
    ("FedProx non-IID + KD",      "experiment-6/eval_full/predictions.json"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pairwise statistical tests across experiments.")
    p.add_argument("--results-root", type=Path, default=Path("results/"))
    p.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    return p.parse_args(argv)


def _verify_targets_consistent(root: Path, experiments: list[tuple[str, str]], domain: str) -> list[int]:
    """Load target labels and verify they are identical across all experiments."""
    logger = get_logger(__name__)
    key = f"{domain}_targets"
    reference_targets: list[int] | None = None
    reference_name: str = ""

    for name, rel_path in experiments:
        path = root / rel_path
        if not path.exists():
            logger.warning("Missing predictions.json for %s at %s — skipping", name, path)
            continue
        with open(path) as f:
            data = json.load(f)
        targets = data.get(key, [])
        if reference_targets is None:
            reference_targets = targets
            reference_name = name
        else:
            if targets != reference_targets:
                logger.warning(
                    "Target labels for '%s' differ from '%s' (%d vs %d samples) — "
                    "experiments may use different test splits",
                    name, reference_name, len(targets), len(reference_targets),
                )
            else:
                logger.info("Targets for '%s' match reference (%d samples).", name, len(targets))

    if reference_targets is None:
        raise RuntimeError("No predictions.json found — cannot run statistical tests.")
    return reference_targets


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = args.results_root.resolve()

    setup_root_logger(log_dir=root, level="INFO")
    logger = get_logger(__name__)

    # Filter to experiments that have predictions.json
    available = [(name, rel) for name, rel in _EXPERIMENTS if (root / rel).exists()]
    if len(available) < 2:
        logger.error("Need at least 2 experiments with predictions.json. Found: %d", len(available))
        sys.exit(1)
    logger.info("Found %d experiments with predictions.json", len(available))

    pred_files = {name: root / rel for name, rel in available}

    lines: list[str] = []

    for domain in ("target", "source"):
        logger.info("\n=== %s domain ===", domain.upper())

        targets = _verify_targets_consistent(root, available, domain)
        logger.info("Loaded %d %s-domain targets.", len(targets), domain)

        df = compare_methods(
            predictions_files=pred_files,
            targets=targets,
            domain=domain,
            alpha=args.alpha,
        )

        out_csv = root / f"statistical_tests_{domain}.csv"
        df.to_csv(out_csv, index=False)
        logger.info("Saved %s-domain tests → %s", domain, out_csv)

        # Count significant pairs
        n_sig_t   = int(df["t_significant"].sum())
        n_sig_mn  = int(df["mcnemar_significant"].sum())
        n_total   = len(df)
        lines.append(f"\n{'='*60}")
        lines.append(f"Domain: {domain.upper()}  |  α={args.alpha}")
        lines.append(f"{'='*60}")
        lines.append(f"Total pairs tested: {n_total}")
        lines.append(f"Significant (paired t-test):   {n_sig_t}/{n_total}")
        lines.append(f"Significant (McNemar's test):  {n_sig_mn}/{n_total}")
        lines.append("")
        lines.append(df.to_string(index=False))

    summary_text = "\n".join(lines)
    summary_path = root / "statistical_tests_summary.txt"
    summary_path.write_text(summary_text)
    logger.info("\nSummary written → %s", summary_path)
    print(summary_text)


if __name__ == "__main__":
    main()
