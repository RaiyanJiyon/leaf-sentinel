"""
scripts/summarize_ablations.py
--------------------------------
Build a summary table of all 5 ablation study runs from their training logs.

Each ablation directory contains:
  results/ablation/ablation N/<run_name>/
      federated_log.csv      — per-round metrics (round, loss, train_acc, target_acc, target_f1, source_acc)
      config_used.json       — hyperparameters used
      checkpoints/best_model.pt

Outputs:
  results/ablation/ablation_summary.csv
  results/ablation/ablation_summary.md
  results/ablation/ablation_eval_commands.sh   — Kaggle commands to run evaluate_model.py

Usage:
    python scripts/summarize_ablations.py [--results-root ./results/]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from utils.logging_utils import get_logger, setup_root_logger


# Ablation directory structure:
#   results/ablation/ablation {N}/{run_name}/
_ABLATION_DIRS = [
    ("KD Temperature T=2",       "ablation 1"),
    ("KD Temperature T=8",       "ablation 2"),
    ("KD Temperature T=16",      "ablation 3"),
    ("IID vs non-IID (non-IID)", "ablation 4"),
    ("Adaptive KD (T=4)",        "ablation 5"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarise ablation study results from training logs.")
    p.add_argument("--results-root", type=Path, default=Path("results/"))
    return p.parse_args(argv)


def _best_eval_row(log_path: Path) -> dict | None:
    """Return the row from federated_log.csv that has the best non-NaN target_f1."""
    df = pd.read_csv(log_path, names=["round", "loss", "train_acc", "target_acc", "target_f1", "source_acc"])
    # Drop header row if it was included as data
    df = df[pd.to_numeric(df["round"], errors="coerce").notna()].copy()
    df["round"] = df["round"].astype(int)
    df["target_f1"]  = pd.to_numeric(df["target_f1"],  errors="coerce")
    df["target_acc"] = pd.to_numeric(df["target_acc"], errors="coerce")
    df["source_acc"] = pd.to_numeric(df["source_acc"], errors="coerce")

    eval_rows = df.dropna(subset=["target_f1"])
    if eval_rows.empty:
        return None

    best_idx = eval_rows["target_f1"].idxmax()
    row = eval_rows.loc[best_idx]
    return {
        "best_round":    int(row["round"]),
        "target_acc":    float(row["target_acc"]),
        "target_f1":     float(row["target_f1"]),
        "source_acc":    float(row["source_acc"]) if pd.notna(row["source_acc"]) else None,
        "total_rounds":  int(df["round"].max()),
        "eval_rounds":   int(len(eval_rows)),
    }


def _load_ablation(ablation_root: Path, display_name: str, logger) -> dict | None:
    """Parse one ablation directory and return a summary dict."""
    # Find the single run sub-directory
    run_dirs = [d for d in ablation_root.iterdir() if d.is_dir() and (d / "federated_log.csv").exists()]
    if not run_dirs:
        logger.warning("No run subdir in %s — skipping.", ablation_root)
        return None
    run_dir = run_dirs[0]

    log_path = run_dir / "federated_log.csv"
    cfg_path = run_dir / "config_used.json"
    ckpt_path = run_dir / "checkpoints" / "best_model.pt"
    eval_metrics_path = ablation_root / "eval_full" / "metrics.json"

    # Load config
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    kd_cfg = cfg.get("knowledge_distillation", {})
    fl_cfg = cfg.get("federated_learning", {})

    # Extract hyperparameters
    temperature   = kd_cfg.get("temperature", "?")
    alpha_kd      = kd_cfg.get("alpha", "?")
    adaptive      = kd_cfg.get("adaptive", False)
    algorithm     = fl_cfg.get("algorithm", "?")
    iid_mode      = fl_cfg.get("iid_mode", False)
    num_rounds_cfg = fl_cfg.get("num_rounds", "?")
    local_epochs  = fl_cfg.get("local_epochs", "?")
    non_iid_alpha = fl_cfg.get("non_iid_alpha", "?")
    val_every     = fl_cfg.get("val_every_n_rounds", "?")

    # Best metrics from training log
    best = _best_eval_row(log_path)

    # If full eval results exist (from evaluate_model.py on Kaggle), prefer those
    eval_metrics = None
    if eval_metrics_path.exists():
        with open(eval_metrics_path) as f:
            eval_metrics = json.load(f)
        logger.info("  Found eval_full/metrics.json for %s", display_name)

    row = {
        "Ablation":          display_name,
        "Run Dir":           run_dir.name,
        "Algorithm":         algorithm,
        "IID Mode":          iid_mode,
        "KD Temperature":    temperature,
        "KD Alpha":          alpha_kd,
        "Adaptive KD":       adaptive,
        "non_iid_alpha":     non_iid_alpha,
        "Rounds Configured": num_rounds_cfg,
        "Rounds Completed":  best["total_rounds"] if best else "?",
        "Eval Rounds":       best["eval_rounds"] if best else 0,
        "Best Round":        best["best_round"] if best else None,
        "Target Acc (%)":    round(best["target_acc"] * 100, 2) if best else None,
        "Target F1 (%)":     round(best["target_f1"] * 100, 2) if best else None,
        "Source Acc (%)":    round(best["source_acc"] * 100, 2) if (best and best["source_acc"]) else None,
        "Source F1 (%)":     None,   # requires evaluate_model.py
        "Checkpoint":        str(ckpt_path) if ckpt_path.exists() else "missing",
        "Eval Status":       "eval_full done" if eval_metrics else "needs Kaggle eval",
    }

    # Override with full eval if available
    if eval_metrics:
        row["Target Acc (%)"]  = round(float(eval_metrics.get("target_accuracy", 0)) * 100, 2)
        row["Target F1 (%)"]   = round(float(eval_metrics.get("target_macro_f1",  0)) * 100, 2)
        row["Source Acc (%)"]  = round(float(eval_metrics.get("source_accuracy",  0)) * 100, 2)
        row["Source F1 (%)"]   = round(float(eval_metrics.get("source_macro_f1",  0)) * 100, 2)
        row["Eval Status"]     = "eval_full done"

    return row


def _build_eval_commands(rows: list[dict], results_root: Path) -> str:
    """Generate Kaggle shell commands to run evaluate_model.py on all ablation checkpoints."""
    lines = [
        "#!/usr/bin/env bash",
        "# evaluate_model.py commands for all 5 ablation checkpoints",
        "# Run on Kaggle GPU (requires full PlantVillage + PlantDoc datasets)",
        "# Outputs will be written to results/ablation/ablation N/eval_full/",
        "",
        "set -e",
        "",
    ]
    for row in rows:
        ckpt = row["Checkpoint"]
        abl_name = row["Ablation"].replace(" ", "_").replace("=", "").replace("/", "_")
        # Derive output dir from checkpoint path
        ckpt_path = Path(ckpt)
        ablation_dir = ckpt_path.parent.parent.parent  # ablation N/
        out_dir = ablation_dir / "eval_full"
        lines.append(f"# {row['Ablation']}")
        lines.append(f"python scripts/evaluate_model.py \\")
        lines.append(f"    --checkpoint \"{ckpt}\" \\")
        lines.append(f"    --config config/config.yaml \\")
        lines.append(f"    --output \"{out_dir}\"")
        lines.append("")
    return "\n".join(lines)


def _rows_to_markdown(rows: list[dict]) -> str:
    """Format summary rows as a Markdown table."""
    # Select display columns
    cols = [
        "Ablation", "KD Temperature", "Adaptive KD", "Best Round",
        "Target Acc (%)", "Target F1 (%)", "Source Acc (%)", "Source F1 (%)",
        "Rounds Completed", "Eval Status",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep    = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines  = [header, sep]
    for row in rows:
        vals = [str(row.get(c, "N/A") or "N/A") for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = args.results_root.resolve()
    ablation_root = root / "ablation"

    setup_root_logger(log_dir=ablation_root, level="INFO")
    logger = get_logger(__name__)
    logger.info("Scanning ablation results in %s", ablation_root)

    rows: list[dict] = []
    for display_name, folder in _ABLATION_DIRS:
        abl_dir = ablation_root / folder
        if not abl_dir.is_dir():
            logger.warning("Ablation dir not found: %s — skipping.", abl_dir)
            continue
        logger.info("Processing %s / %s ...", folder, display_name)
        row = _load_ablation(abl_dir, display_name, logger)
        if row:
            rows.append(row)

    if not rows:
        logger.error("No ablation results found.")
        sys.exit(1)

    df = pd.DataFrame(rows)

    # CSV
    csv_path = ablation_root / "ablation_summary.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved ablation_summary.csv → %s", csv_path)

    # Markdown
    md_path = ablation_root / "ablation_summary.md"
    md_content = "# Ablation Study Summary\n\n"
    md_content += "> Metrics from `federated_log.csv` (best eval round). "
    md_content += "Source F1 requires `evaluate_model.py` on Kaggle GPU.\n\n"
    md_content += _rows_to_markdown(rows)
    md_content += "\n\n## Notes\n"
    md_content += "- Ablation 3 (T=16) stopped at round 13 — never reached a `val_every_n_rounds=5` eval checkpoint.\n"
    md_content += "- Target Acc/F1 from training log are evaluated on PlantDoc test split at the best round.\n"
    md_content += "- For full Source F1 and confusion matrices, run the Kaggle eval commands in `ablation_eval_commands.sh`.\n"
    md_path.write_text(md_content)
    logger.info("Saved ablation_summary.md → %s", md_path)

    # Eval commands shell script
    sh_path = ablation_root / "ablation_eval_commands.sh"
    sh_path.write_text(_build_eval_commands(rows, root))
    sh_path.chmod(0o755)
    logger.info("Saved eval commands → %s", sh_path)

    print("\n=== Ablation Summary ===")
    display_cols = [
        "Ablation", "KD Temperature", "Adaptive KD",
        "Target Acc (%)", "Target F1 (%)", "Source Acc (%)",
        "Rounds Completed", "Eval Status",
    ]
    print(df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
