"""
scripts/generate_results_table.py
-----------------------------------
Aggregate all experiment results into a unified summary table.

Scans the results root directory for:
    - experiments/experiment-N/  →  final_metrics.json (FL experiments)
    - centralized_student_*/     →  final_metrics.json (centralized baseline)
    - local_only_*/              →  per_client_metrics.json (local-only baseline)
    - eval_*/                    →  metrics.json (from evaluate_model.py)

Merges all available data into a single table and writes:
    results/summary_table.csv       — CSV for analysis
    results/summary_table.md        — Markdown for the paper / README
    results/domain_gap_analysis.json — Gap analysis across methods

Usage:
    python scripts/generate_results_table.py \
        [--results-root ./results/] \
        [--output results/] \
        [--student-size-mb 6.22]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from evaluation.analysis_utils import compute_domain_gap_analysis, format_results_table
from utils.logging_utils import get_logger, setup_root_logger

# Student model size: actual .pt checkpoint file size as reported by training
# (matches federated_training_results.md and centralized_student_final final_metrics.json)
_STUDENT_SIZE_MB = 6.22


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate summary table from all experiment results."
    )
    parser.add_argument(
        "--results-root", type=Path, default=Path("results/"),
        help="Root directory containing all experiment result folders.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output directory. Defaults to --results-root.",
    )
    parser.add_argument(
        "--student-size-mb", type=float, default=_STUDENT_SIZE_MB,
        help=f"Student model size in MB (default: {_STUDENT_SIZE_MB:.2f}).",
    )
    return parser.parse_args(argv)


# ── Loader helpers ────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict | list | None:
    """Load JSON from path; return None if file doesn't exist or is invalid."""
    if not path.exists():
        return None
    with open(path) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return None


def _build_row_from_eval_only(method_name: str, eval_metrics: dict, student_size_mb: float) -> dict:
    """Build a result row when only eval_full/metrics.json is available (no training metadata)."""
    return {
        "method":              method_name,
        "algorithm":           "",
        "iid_mode":            False,
        "use_kd":              False,
        "num_rounds":          None,
        "model_size_mb":       round(student_size_mb, 2),
        "comm_per_round_mb":   round(student_size_mb, 2),
        "total_comm_mb":       None,
        "source_accuracy":     float(eval_metrics.get("source_accuracy", 0.0)),
        "source_macro_f1":     float(eval_metrics.get("source_macro_f1", 0.0)),
        "target_accuracy":     float(eval_metrics.get("target_accuracy", 0.0)),
        "target_macro_f1":     float(eval_metrics.get("target_macro_f1", 0.0)),
        "domain_gap_accuracy": float(eval_metrics.get("domain_gap_accuracy", 0.0)),
        "domain_gap_f1":       float(eval_metrics.get("domain_gap_f1", 0.0)),
    }


def _load_fl_experiment(exp_dir: Path, student_size_mb: float) -> dict | None:
    """Parse one FL experiment directory (experiment-N/) into a result dict."""
    # Find the run sub-directory that contains final_metrics.json
    final_metrics_paths = sorted(exp_dir.glob("*/final_metrics.json"))
    if not final_metrics_paths:
        # Try best-model summary if final_metrics.json absent (interrupted exp)
        summary_path = exp_dir / "all_experiments_summary.json"
        data = _load_json(summary_path)
        if not data:
            # Fallback: build row purely from eval_full/metrics.json
            eval_metrics = _load_json(exp_dir / "eval_full" / "metrics.json")
            if not eval_metrics:
                return None
            # Infer method name by stripping datetime suffix from run subdir name
            run_subdirs = sorted([
                d for d in exp_dir.iterdir()
                if d.is_dir() and d.name != "eval_full"
            ])
            if run_subdirs:
                method_name = re.sub(r'_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$', '', run_subdirs[0].name)
            else:
                method_name = exp_dir.name
            return _build_row_from_eval_only(method_name, eval_metrics, student_size_mb)
        # summary is a list with one entry
        if isinstance(data, list):
            data = data[0]
        return _build_row_from_summary(data, student_size_mb)

    fm_path = final_metrics_paths[-1]   # latest run
    data = _load_json(fm_path)
    if data is None:
        return None

    run_dir = fm_path.parent

    # Try to merge with evaluate_model.py output if present
    eval_metrics = _load_eval_metrics(exp_dir, run_dir)

    return _build_row_from_final_metrics(data, eval_metrics, student_size_mb, run_dir)


def _load_eval_metrics(exp_dir: Path, run_dir: Path) -> dict | None:
    """Look for metrics.json from evaluate_model.py output."""
    # Common locations: eval_<run_name>/ or eval/ inside the experiment dir
    for candidate in [
        exp_dir / "eval_full" / "metrics.json",
        exp_dir / f"eval_{run_dir.name}" / "metrics.json",
        exp_dir / "eval" / "metrics.json",
        run_dir / "eval_full" / "metrics.json",
        run_dir / "eval" / "metrics.json",
    ]:
        data = _load_json(candidate)
        if data:
            return data
    return None


def _build_row_from_final_metrics(
    data: dict,
    eval_metrics: dict | None,
    student_size_mb: float,
    run_dir: Path,
) -> dict:
    """Build a result row from final_metrics.json, optionally merged with eval."""
    num_rounds = int(data.get("num_rounds", 0))
    total_comm_mb = num_rounds * 2 * student_size_mb  # upload + download each round

    row: dict = {
        "method":              data.get("name", run_dir.name),
        "algorithm":           data.get("algorithm", ""),
        "iid_mode":            data.get("iid_mode", False),
        "use_kd":              data.get("use_kd", False),
        "num_rounds":          num_rounds,
        "model_size_mb":       round(student_size_mb, 2),
        "comm_per_round_mb":   round(student_size_mb, 2),   # full model each round
        "total_comm_mb":       round(total_comm_mb, 2),
        # From training logs (final-round values)
        "source_accuracy":     float(data.get("final_source_acc",   data.get("final_mean_acc", 0))),
        "target_accuracy":     float(data.get("final_target_acc", 0)),
        "target_macro_f1":     float(data.get("final_target_f1", 0)),
    }

    # If eval metrics are available (from evaluate_model.py) they are more accurate
    if eval_metrics:
        row.update({
            "source_accuracy":    float(eval_metrics.get("source_accuracy",   row["source_accuracy"])),
            "source_macro_f1":    float(eval_metrics.get("source_macro_f1",   0.0)),
            "target_accuracy":    float(eval_metrics.get("target_accuracy",   row["target_accuracy"])),
            "target_macro_f1":    float(eval_metrics.get("target_macro_f1",   row["target_macro_f1"])),
            "domain_gap_accuracy": float(eval_metrics.get("domain_gap_accuracy", 0.0)),
            "domain_gap_f1":       float(eval_metrics.get("domain_gap_f1",       0.0)),
        })
    else:
        # Source Macro-F1 and Gap F1 not stored in training logs — mark as None
        row["source_macro_f1"]    = None
        row["domain_gap_accuracy"] = round(row["source_accuracy"] - row["target_accuracy"], 6)
        row["domain_gap_f1"]       = None

    return row


def _build_row_from_summary(data: dict, student_size_mb: float) -> dict:
    """Build result row from all_experiments_summary.json entry (interrupted exps)."""
    num_rounds = int(data.get("num_rounds", 0))
    rounds_configured = data.get("rounds_configured")
    total_comm_mb = num_rounds * 2 * student_size_mb

    return {
        "method":              data.get("name", ""),
        "algorithm":           data.get("algorithm", ""),
        "iid_mode":            data.get("iid_mode", False),
        "use_kd":              data.get("use_kd", False),
        "num_rounds":          num_rounds,
        "rounds_configured":   rounds_configured,
        "model_size_mb":       round(student_size_mb, 2),
        "comm_per_round_mb":   round(student_size_mb, 2),
        "total_comm_mb":       round(total_comm_mb, 2),
        "source_accuracy":     float(data.get("final_source_acc", data.get("final_mean_acc", 0))),
        "source_macro_f1":     None,
        "target_accuracy":     float(data.get("final_target_acc", 0)),
        "target_macro_f1":     float(data.get("final_target_f1", 0)),
        "domain_gap_accuracy": round(
            float(data.get("final_source_acc", data.get("final_mean_acc", 0)))
            - float(data.get("final_target_acc", 0)), 6
        ),
        "domain_gap_f1":       None,
    }


def _load_centralized(results_root: Path, student_size_mb: float) -> dict | None:
    """Parse centralized student baseline results."""
    dirs = sorted(results_root.glob("centralized_student_*"))
    if not dirs:
        return None

    run_dir = dirs[-1]
    fm_path = run_dir / "final_metrics.json"
    data = _load_json(fm_path)

    eval_metrics = (_load_json(run_dir / "eval_full" / "metrics.json")
                    or _load_json(run_dir / "eval" / "metrics.json")
                    or _load_json(results_root / "centralized" / "eval_full" / "metrics.json")
                    or _load_json(results_root / "centralized" / "eval" / "metrics.json"))

    row: dict = {
        "method":              "Centralized Student",
        "algorithm":           "centralized",
        "iid_mode":            True,
        "use_kd":              False,
        "num_rounds":          None,
        "epochs":              None,
        "model_size_mb":       round(student_size_mb, 2),
        "comm_per_round_mb":   None,
        "total_comm_mb":       None,
    }

    if data:
        # Nested under 'student' key in centralized final_metrics.json
        student_data = data.get("student", data)
        row["epochs"] = int(student_data.get("epochs", data.get("epochs", 0))) or None
        row.update({
            "source_accuracy": float(student_data.get("source_val_acc",
                                     student_data.get("final_val_acc",
                                     student_data.get("best_val_acc", 0)))),
            "target_accuracy": float(student_data.get("target_acc",
                                     student_data.get("final_target_acc",
                                     student_data.get("best_target_acc", 0)))),
            # F1 not logged during centralized training
            "target_macro_f1": None,
        })
    else:
        row.update({"source_accuracy": 0.0, "target_accuracy": 0.0, "target_macro_f1": None})

    if eval_metrics:
        row.update({
            "source_accuracy":     float(eval_metrics.get("source_accuracy", row["source_accuracy"])),
            "source_macro_f1":     float(eval_metrics.get("source_macro_f1", 0.0)),
            "target_accuracy":     float(eval_metrics.get("target_accuracy", row["target_accuracy"])),
            "target_macro_f1":     float(eval_metrics.get("target_macro_f1", row["target_macro_f1"])),
            "domain_gap_accuracy": float(eval_metrics.get("domain_gap_accuracy", 0.0)),
            "domain_gap_f1":       float(eval_metrics.get("domain_gap_f1",       0.0)),
        })
    else:
        row["source_macro_f1"]     = None
        row["domain_gap_accuracy"] = round(row["source_accuracy"] - row["target_accuracy"], 6)
        row["domain_gap_f1"]       = None

    return row


def _load_local_only(results_root: Path, student_size_mb: float) -> dict | None:
    """Parse local-only baseline results (per-client average)."""
    dirs = sorted(results_root.glob("local_only_*"))
    if not dirs:
        return None

    run_dir = dirs[-1]
    data = _load_json(run_dir / "per_client_metrics.json")
    eval_metrics = _load_json(run_dir / "eval" / "metrics.json")

    row: dict = {
        "method":              "Local-Only (avg)",
        "algorithm":           "local",
        "iid_mode":            False,
        "use_kd":              False,
        "num_rounds":          None,
        "epochs":              None,
        "model_size_mb":       round(student_size_mb, 2),
        "comm_per_round_mb":   None,
        "total_comm_mb":       None,
        # Local-only trains on PlantDoc directly — source domain never evaluated
        "source_accuracy":     None,
        "source_macro_f1":     None,
        "domain_gap_accuracy": None,
        "domain_gap_f1":       None,
    }

    if data and isinstance(data, dict):
        row["epochs"] = int(data.get("num_epochs", 0)) or None
        # per_client_metrics.json has mean_best_test_acc at top level
        row["target_accuracy"] = float(
            data.get("mean_best_test_acc",
            data.get("mean_target_acc",
            data.get("final_target_acc", 0)))
        )
        # F1 not logged in local-only training
        row["target_macro_f1"] = None
    elif data and isinstance(data, list):
        target_accs = [c.get("final_target_acc", c.get("best_target_acc", 0)) for c in data if isinstance(c, dict)]
        target_f1s  = [c.get("final_target_f1",  c.get("best_target_f1",  0)) for c in data if isinstance(c, dict)]
        row["target_accuracy"]  = round(sum(target_accs) / len(target_accs), 6) if target_accs else 0.0
        row["target_macro_f1"]  = None
    else:
        row["target_accuracy"] = 0.0
        row["target_macro_f1"] = None

    if eval_metrics:
        row.update({
            "source_accuracy":     float(eval_metrics.get("source_accuracy",    row["source_accuracy"])),
            "source_macro_f1":     float(eval_metrics.get("source_macro_f1",    0.0)),
            "target_accuracy":     float(eval_metrics.get("target_accuracy",    row["target_accuracy"])),
            "target_macro_f1":     float(eval_metrics.get("target_macro_f1",   row["target_macro_f1"])),
            "domain_gap_accuracy": float(eval_metrics.get("domain_gap_accuracy", 0.0)),
            "domain_gap_f1":       float(eval_metrics.get("domain_gap_f1",        0.0)),
        })

    return row


def _to_display_method(row: dict) -> str:
    """Map internal method names to display names for the table."""
    name = row.get("method", "")
    mapping = {
        "fedavg_iid_nokd":       "FedAvg IID (no KD)",
        "fedavg_noniid_nokd":    "FedAvg non-IID (no KD)",
        "fedprox_noniid_nokd":   "FedProx non-IID (no KD)",
        "fedavg_iid_kd":         "FedAvg IID + KD",
        "fedavg_noniid_kd":      "FedAvg non-IID + KD",
        "fedprox_noniid_kd":     "FedProx non-IID + KD",
        "Centralized Student":   "Centralized (no FL)",
        "Local-Only (avg)":      "Local-Only (no FL)",
    }
    return mapping.get(name, name)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results_root = args.results_root.resolve()
    output_dir   = (args.output or results_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_root_logger(log_dir=output_dir, level="INFO")
    logger = get_logger(__name__)
    logger.info("Scanning results root: %s", results_root)

    student_mb = args.student_size_mb
    rows: list[dict] = []

    # ── Baselines ─────────────────────────────────────────────────────────────
    centralized = _load_centralized(results_root, student_mb)
    if centralized:
        rows.append(centralized)
        logger.info("Loaded centralized baseline.")

    local = _load_local_only(results_root, student_mb)
    if local:
        rows.append(local)
        logger.info("Loaded local-only baseline.")

    # ── FL Experiments (experiment-1 through experiment-6) ───────────────────
    exp_dirs = sorted(results_root.glob("experiment-*"))
    for exp_dir in exp_dirs:
        if not exp_dir.is_dir():
            continue
        row = _load_fl_experiment(exp_dir, student_mb)
        if row:
            rows.append(row)
            logger.info("Loaded %s from %s", row.get("method", "?"), exp_dir.name)
        else:
            logger.warning("No results found in %s", exp_dir)

    if not rows:
        logger.error("No results found. Check --results-root path.")
        sys.exit(1)

    # ── Add display names ─────────────────────────────────────────────────────
    for row in rows:
        row["display_method"] = _to_display_method(row)

    # ── Domain gap analysis (only methods with real target F1 values) ─────────
    analysis_input = [
        {
            "method":          r["display_method"],
            "source_macro_f1": r.get("source_macro_f1") or 0.0,
            "target_macro_f1": r.get("target_macro_f1") or 0.0,
            "domain_gap_f1":   r.get("domain_gap_f1")   or 0.0,
        }
        for r in rows
        # Only include methods where target F1 was actually measured (>0)
        if (r.get("target_macro_f1") or 0.0) > 0.0
    ]
    gap_analysis = compute_domain_gap_analysis(analysis_input)
    gap_path = output_dir / "domain_gap_analysis.json"
    with open(gap_path, "w") as f:
        json.dump(gap_analysis, f, indent=2)
    logger.info("Domain gap analysis saved → %s", gap_path)

    # ── Build display DataFrame ───────────────────────────────────────────────
    display_rows = []
    for row in rows:
        display_rows.append({
            "method":              row["display_method"],
            "source_accuracy":     row.get("source_accuracy", 0.0),
            "source_macro_f1":     row.get("source_macro_f1", 0.0),
            "target_accuracy":     row.get("target_accuracy", 0.0),
            "target_macro_f1":     row.get("target_macro_f1", 0.0),
            "domain_gap_accuracy": row.get("domain_gap_accuracy", 0.0),
            "domain_gap_f1":       row.get("domain_gap_f1",       0.0),
            "model_size_mb":       row.get("model_size_mb"),
            "comm_per_round_mb":   row.get("comm_per_round_mb"),
            "total_rounds":        row.get("num_rounds"),
            "total_comm_mb":       row.get("total_comm_mb"),
        })

    df_display = format_results_table(display_rows)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    # Raw numeric CSV
    raw_rows = []
    for row in rows:
        # Determine if experiment was interrupted
        interrupted = row.get("use_kd") and row.get("iid_mode") is False
        rounds_configured = row.get("rounds_configured")
        num_rounds = row.get("num_rounds")
        epochs = row.get("epochs")
        rounds_str = (
            f"{num_rounds}/{rounds_configured}*"
            if rounds_configured and rounds_configured != num_rounds
            else (num_rounds if num_rounds is not None else (f"{epochs}ep" if epochs else "-"))
        )

        def _pct(v):
            return f"{v*100:.2f}" if v is not None else "N/A"

        raw_rows.append({
            "Method":            row["display_method"],
            "Algorithm":         row.get("algorithm", ""),
            "IID":               row.get("iid_mode", False),
            "KD":                row.get("use_kd", False),
            "Rounds":            rounds_str,
            "Source Acc (%)": _pct(row.get("source_accuracy")),
            "Source Macro-F1 (%)": _pct(row.get("source_macro_f1")),
            "Target Acc (%)": _pct(row.get("target_accuracy")),
            "Target Macro-F1 (%)": _pct(row.get("target_macro_f1")),
            "Gap Acc (pp)":  _pct(row.get("domain_gap_accuracy")),
            "Gap F1 (pp)":   _pct(row.get("domain_gap_f1")),
            "Model MB":          row.get("model_size_mb"),
            "Comm/Round MB":     row.get("comm_per_round_mb"),
            "Total Comm MB":     row.get("total_comm_mb"),
        })

    df_raw = pd.DataFrame(raw_rows)
    csv_path = output_dir / "summary_table.csv"
    df_raw.to_csv(csv_path, index=False)
    logger.info("CSV table saved → %s", csv_path)

    # ── Save Markdown ─────────────────────────────────────────────────────────
    md_path = output_dir / "summary_table.md"
    with open(md_path, "w") as f:
        f.write("# Phase 5 Experiment Results Summary\n\n")
        f.write(df_raw.to_markdown(index=False))
        f.write("\n\n")
        f.write("**Notes:**\n")
        f.write("- Source Macro-F1 / Gap F1: N/A = not recorded in training logs (run `scripts/evaluate_model.py` to compute)\n")
        f.write("- Local-Only Source Acc: N/A = local models trained on PlantDoc only, never evaluated on PlantVillage\n")
        f.write("- Rounds marked `13/15*` or `15/20*` = interrupted by Kaggle 12h time limit; metrics shown are from best checkpoint (round 5)\n")
        f.write("\n")
        f.write("## Domain Gap Analysis (FL experiments with recorded Target F1)\n\n")
        if gap_analysis:
            f.write(f"- **Best target F1**: {gap_analysis.get('best_target_f1_method')} "
                    f"({gap_analysis.get('best_target_f1', 0)*100:.2f}%)\n")
            f.write(f"- **Worst target F1 (among FL)**: {gap_analysis.get('worst_target_f1_method')} "
                    f"({gap_analysis.get('worst_target_f1', 0)*100:.2f}%)\n")
            f.write(f"- **Mean target F1 (FL only)**: {gap_analysis.get('mean_target_f1', 0)*100:.2f}%\n")
    logger.info("Markdown table saved → %s", md_path)

    # ── Print to stdout ───────────────────────────────────────────────────────
    print("\n" + df_raw.to_string(index=False))
    print(f"\nSummary table written to: {csv_path}")
    print(f"Markdown table written to: {md_path}")
    print(f"Domain gap analysis written to: {gap_path}")


if __name__ == "__main__":
    main()
