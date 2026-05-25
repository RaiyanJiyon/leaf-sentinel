"""
utils/visualization.py
------------------------
Plotting utilities for Fed-EdgeCrop experiment results.

All functions use matplotlib with the Agg (non-interactive) backend so
they work on headless servers. Each function saves the figure to disk
and returns the output path.

Figures produced:
  convergence_curves.png      — training accuracy per round, all methods
  target_f1_comparison.png    — final target-domain macro-F1 bar chart
  domain_gap.png              — source vs target F1 per method
  client_accuracy.png         — per-client accuracy (local-only baseline)
  accuracy_vs_model_size.png  — scatter: model size vs target F1
  communication_efficiency.png— cumulative comm cost vs rounds
  training_loss_curves.png    — training loss per round, all methods
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Matplotlib setup — Agg backend MUST be set before pyplot import
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Consistent colour palette keyed by experiment name fragment
_PALETTE: Dict[str, str] = {
    "fedavg_iid_nokd":      "#1f77b4",   # blue
    "fedavg_noniid_nokd":   "#ff7f0e",   # orange
    "fedprox_noniid_nokd":  "#2ca02c",   # green
    "fedavg_iid_kd":        "#9467bd",   # purple
    "fedavg_noniid_kd":     "#d62728",   # red
    "fedprox_noniid_kd":    "#8c564b",   # brown
    "centralized":          "#17becf",   # cyan
    "local_only":           "#7f7f7f",   # grey
}

_LABEL_MAP: Dict[str, str] = {
    "fedavg_iid_nokd":      "FedAvg IID (no KD)",
    "fedavg_noniid_nokd":   "FedAvg non-IID (no KD)",
    "fedprox_noniid_nokd":  "FedProx non-IID (no KD)",
    "fedavg_iid_kd":        "FedAvg IID + KD",
    "fedavg_noniid_kd":     "FedAvg non-IID + KD",
    "fedprox_noniid_kd":    "FedProx non-IID + KD",
    "centralized":          "Centralized (upper bound)",
    "local_only":           "Target-Domain Oracle",
}

_FIG_DPI   = 150
_FIG_SIZE  = (10, 6)


def _get_color(name: str) -> str:
    for key, color in _PALETTE.items():
        if key in name:
            return color
    return "#333333"


def _get_label(name: str) -> str:
    for key, label in _LABEL_MAP.items():
        if key in name:
            return label
    return name


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure → %s", path)
    return path


# ===========================================================================
# 1. Convergence curves
# ===========================================================================

def plot_convergence_curves(
    histories: Dict[str, List[float]],
    output_path: Path,
    metric: str = "mean_train_acc",
    title: str = "FL Training Convergence (Source Domain)",
    ylabel: str = "Mean Client Train Accuracy",
) -> Path:
    """Line plot: round vs training metric for each FL method.

    Args:
        histories:   {experiment_name: [value_per_round]}
        output_path: Destination PNG path.
        metric:      Name of the metric (used in axis label).
        title:       Plot title.
        ylabel:      Y-axis label.

    Returns:
        Path to saved PNG.
    """
    fig, ax = plt.subplots(figsize=_FIG_SIZE)

    for name, values in histories.items():
        rounds = list(range(len(values)))
        ax.plot(
            rounds, values,
            color=_get_color(name),
            label=_get_label(name),
            linewidth=2,
            marker="o",
            markersize=3,
        )

    ax.set_xlabel("Communication Round", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)

    return _save(fig, Path(output_path))


# ===========================================================================
# 2. Target F1 comparison bar chart
# ===========================================================================

def plot_target_f1_comparison(
    results: List[Dict],
    output_path: Path,
    title: str = "Target-Domain Macro F1 — All Methods",
) -> Path:
    """Horizontal bar chart comparing final target-domain F1 across methods.

    Args:
        results: List of dicts, each with keys:
                   "name"  (str)  — experiment name
                   "f1"    (float)— target-domain macro F1
                   Optionally "is_baseline": True to add a marker.
        output_path: Destination PNG path.
        title:       Plot title.

    Returns:
        Path to saved PNG.
    """
    names  = [_get_label(r["name"]) for r in results]
    f1s    = [r["f1"] for r in results]
    colors = [_get_color(r["name"]) for r in results]

    fig, ax = plt.subplots(figsize=(10, max(4, len(results) * 0.7)))
    bars = ax.barh(names, f1s, color=colors, height=0.6, edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bar, val in zip(bars, f1s):
        ax.text(
            bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", ha="left", fontsize=9,
        )

    ax.set_xlabel("Macro F1 (Target Domain — PlantDoc)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, max(f1s) * 1.2 if f1s else 1.0)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.invert_yaxis()

    return _save(fig, Path(output_path))


# ===========================================================================
# 3. Domain gap bar chart
# ===========================================================================

def plot_domain_gap_by_crop(
    per_method_results: List[Dict],
    output_path: Path,
    title: str = "Domain Gap: Source vs Target F1 per Method",
) -> Path:
    """Grouped bar chart: source F1 and target F1 side by side per method.

    If source_macro_f1 is 0 for all (no source eval was run), shows
    only the target F1 as a single bar chart with a note.

    Args:
        per_method_results: List of dicts with keys:
                              "method", "source_macro_f1", "target_macro_f1"
        output_path:        Destination PNG path.
        title:              Plot title.

    Returns:
        Path to saved PNG.
    """
    methods     = [r["method"] for r in per_method_results]
    target_f1s  = [r["target_macro_f1"] for r in per_method_results]
    source_f1s  = [r.get("source_macro_f1", 0.0) for r in per_method_results]
    has_source  = any(v > 0 for v in source_f1s)

    x = np.arange(len(methods))
    width = 0.35 if has_source else 0.6

    fig, ax = plt.subplots(figsize=_FIG_SIZE)

    if has_source:
        bars_src = ax.bar(x - width / 2, source_f1s, width, label="Source (PlantVillage)", color="#4878cf", alpha=0.85)
        bars_tgt = ax.bar(x + width / 2, target_f1s, width, label="Target (PlantDoc)",     color="#e8614b", alpha=0.85)
        for bar in bars_src:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
        for bar in bars_tgt:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
        ax.legend(fontsize=10)
    else:
        bars = ax.bar(x, target_f1s, width, color="#e8614b", alpha=0.85, label="Target (PlantDoc)")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(0.02, 0.97, "Note: Source F1 not evaluated for these experiments",
                transform=ax.transAxes, fontsize=8, color="grey", va="top")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Macro F1", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(target_f1s) * 1.3 if target_f1s else 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    return _save(fig, Path(output_path))


# ===========================================================================
# 4. Client accuracy timeline (local-only)
# ===========================================================================

def plot_client_accuracy_timeline(
    per_client: List[Dict],
    output_path: Path,
    title: str = "Per-Client Best Accuracy (Local-Only Baseline)",
) -> Path:
    """Bar chart of per-client best test accuracy from local-only training.

    Args:
        per_client:  List of dicts with keys "client_id", "best_test_acc",
                     "num_samples".
        output_path: Destination PNG path.
        title:       Plot title.

    Returns:
        Path to saved PNG.
    """
    client_ids  = [f"Client {r['client_id']}" for r in per_client]
    accs        = [r["best_test_acc"] for r in per_client]
    sizes       = [r.get("num_samples", 0) for r in per_client]
    mean_acc    = float(np.mean(accs))

    fig, ax = plt.subplots(figsize=_FIG_SIZE)
    bar_colors = ["#4c72b0" if a >= mean_acc else "#dd8452" for a in accs]
    bars = ax.bar(client_ids, accs, color=bar_colors, edgecolor="white", linewidth=0.5)

    for bar, acc, n in zip(bars, accs, sizes):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{acc:.2f}\n(n={n})", ha="center", va="bottom", fontsize=8,
        )

    ax.axhline(mean_acc, color="red", linestyle="--", linewidth=1.5,
               label=f"Mean = {mean_acc:.3f}")
    ax.set_ylabel("Best Test Accuracy", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylim(0, min(1.0, max(accs) * 1.3))
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.xticks(rotation=20)

    return _save(fig, Path(output_path))


# ===========================================================================
# 5. Accuracy vs model size scatter
# ===========================================================================

def plot_accuracy_vs_model_size(
    results: List[Dict],
    output_path: Path,
    title: str = "Target F1 vs Model Size",
    x_key: str = "model_size_mb",
    y_key: str = "target_f1",
) -> Path:
    """Scatter plot: model size (MB) on x-axis, target F1 on y-axis.

    Args:
        results:     List of dicts with keys "name", "model_size_mb",
                     "target_f1". Optionally "marker" (matplotlib marker str).
        output_path: Destination PNG path.
        title:       Plot title.
        x_key:       Key for x-axis values.
        y_key:       Key for y-axis values.

    Returns:
        Path to saved PNG.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for r in results:
        x_val   = r.get(x_key, 0)
        y_val   = r.get(y_key, 0)
        name    = r.get("name", "unknown")
        marker  = r.get("marker", "o")
        ax.scatter(x_val, y_val, color=_get_color(name), s=120,
                   marker=marker, zorder=3, edgecolors="white", linewidths=0.5)
        ax.annotate(
            _get_label(name),
            (x_val, y_val),
            textcoords="offset points", xytext=(6, 4),
            fontsize=8, color=_get_color(name),
        )

    ax.set_xlabel("Model Size (MB)", fontsize=12)
    ax.set_ylabel("Target-Domain Macro F1", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    return _save(fig, Path(output_path))


# ===========================================================================
# 6. Communication efficiency
# ===========================================================================

def plot_communication_efficiency(
    histories: Dict[str, List[float]],
    output_path: Path,
    model_size_mb: float = 6.22,
    num_clients: int = 10,
    title: str = "Communication Cost per Method (All Rounds)",
) -> Path:
    """Bar chart: total communication cost per FL method.

    Since all methods have identical per-round communication cost
    (model_size_mb × num_clients), this chart shows total communication
    cost = num_rounds × per-round cost for each method.

    Args:
        histories:     {experiment_name: [value_per_round]} — used to extract
                       method name and number of rounds.
        output_path:   Destination PNG path.
        model_size_mb: Student model size in MB.
        num_clients:   Number of FL clients.
        title:         Plot title.

    Returns:
        Path to saved PNG.
    """
    mb_per_round = model_size_mb * num_clients   # constant for all methods

    # Extract method names and total communication cost
    methods = []
    costs_mb = []
    colors_list = []

    for name, values in histories.items():
        num_rounds = len(values)
        total_mb = mb_per_round * num_rounds
        methods.append(_get_label(name))
        costs_mb.append(total_mb)
        colors_list.append(_get_color(name))

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(range(len(methods)), costs_mb, color=colors_list, 
                   edgecolor="white", linewidth=1.0, width=0.7)

    # Add value labels on bars
    for bar, cost in zip(bars, costs_mb):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + (max(costs_mb) * 0.02),
                f"{cost:.0f} MB",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Add note about per-round cost
    note_text = f"Per-round cost: {mb_per_round:.1f} MB ({model_size_mb:.2f} MB/client × {num_clients} clients)"
    ax.text(0.5, 0.98, note_text, transform=ax.transAxes,
            fontsize=9, ha="center", va="top", color="gray",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.7))

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Total Communication (MB)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(costs_mb) * 1.2 if costs_mb else 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    return _save(fig, Path(output_path))


# ===========================================================================
# 7. Training loss curves
# ===========================================================================

def plot_training_loss_curves(
    histories: Dict[str, List[float]],
    output_path: Path,
    title: str = "FL Training Loss per Round",
) -> Path:
    """Line plot: round vs mean training loss for each method.

    Args:
        histories:   {experiment_name: [loss_per_round]}
        output_path: Destination PNG path.
        title:       Plot title.

    Returns:
        Path to saved PNG.
    """
    fig, ax = plt.subplots(figsize=_FIG_SIZE)

    for name, values in histories.items():
        rounds = list(range(len(values)))
        ax.plot(
            rounds, values,
            color=_get_color(name),
            label=_get_label(name),
            linewidth=2,
        )

    ax.set_xlabel("Communication Round", fontsize=12)
    ax.set_ylabel("Mean Training Loss", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.4)

    return _save(fig, Path(output_path))


# ===========================================================================
# 8. Summary results table figure (optional, for paper/report)
# ===========================================================================

def plot_results_table(
    results: List[Dict],
    output_path: Path,
    columns: Optional[List[str]] = None,
    title: str = "Experiment Results Summary",
) -> Path:
    """Render a results dict as a matplotlib table figure.

    Args:
        results:     List of result dicts.
        output_path: Destination PNG path.
        columns:     Column keys to include (in order). If None, auto-detects.
        title:       Figure title.

    Returns:
        Path to saved PNG.
    """
    if not results:
        logger.warning("No results to plot as table.")
        return Path(output_path)

    if columns is None:
        columns = ["name", "target_f1", "source_acc", "target_acc", "num_rounds"]

    col_labels = {
        "name":        "Method",
        "target_f1":   "Target F1",
        "source_acc":  "Source Acc",
        "target_acc":  "Target Acc",
        "num_rounds":  "Rounds",
        "model_size_mb": "Size (MB)",
    }

    headers = [col_labels.get(c, c) for c in columns]
    rows = []
    for r in results:
        row = []
        for c in columns:
            val = r.get(c, "—")
            if isinstance(val, float):
                row.append(f"{val:.4f}" if val < 10 else f"{val:.1f}")
            elif c == "name":
                row.append(_get_label(str(val)))
            else:
                row.append(str(val))
        rows.append(row)

    fig, ax = plt.subplots(figsize=(max(10, len(columns) * 1.5), max(3, len(rows) * 0.5 + 1)))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.5)

    # Header styling
    for j in range(len(headers)):
        tbl[0, j].set_facecolor("#2c3e50")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Alternating row colours
    for i in range(1, len(rows) + 1):
        bg = "#f2f2f2" if i % 2 == 0 else "white"
        for j in range(len(headers)):
            tbl[i, j].set_facecolor(bg)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    return _save(fig, Path(output_path))
