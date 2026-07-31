#!/usr/bin/env python3
"""
Regenerate Figures 3 and 4 (convergence_curves.pdf, training_loss_curves.pdf)
using ONLY configurations for which actual per-round federated_log.csv files are
retained in this repository.

IMPORTANT — provenance of the per-round log files
--------------------------------------------------
The log files used here are development / reproducibility run artifacts.
They are NOT the five canonical seeds whose terminal accuracy is reported in
Table II (sourced from results/multiseed_raw_results.json).  Specifically:

  * mean_train_acc  — local client training accuracy averaged per round
                      (NOT the held-out PlantVillage validation / test
                      accuracy shown in Table II's "Src Acc" column).
  * These logs span six separate FedAvg IID (no KD) runs from May–June 2026
    and one FedAvg IID + KD run.  They illustrate round-by-round training
    dynamics only; terminal accuracy comparisons must use Table II.

Per-round logs confirmed to exist
----------------------------------
  FedAvg IID (no KD)  : results/phase1_reproducibility/fedavg_iid_nokd_*/
                         results/phase1_reproducibility-1/fedavg_iid_nokd_*/
                         results/phase2_new_seeds_nokd/fedavg_iid_nokd_*/
                         (6 run directories total)
  FedAvg IID + KD      : results/phase2_new_seeds_kd/fedavg_iid_kd_*/
                         (1 run directory — single run, no std shading)

No per-round logs retained for:
  FedAvg non-IID (no KD), FedProx non-IID (no KD),
  FedAvg non-IID + KD,  FedProx non-IID + KD.
These configurations are therefore NOT plotted.

CSV column names (as written by the actual training harness):
  round, mean_train_loss, mean_train_acc, target_acc, target_f1, source_acc

No synthetic / estimated data is generated.  If a log file is missing the
required column the run is silently skipped.

Shading policy
--------------
A ±1 std shaded band is drawn ONLY when n_runs > 1.  The single FedAvg
IID + KD run is plotted as a plain line with no shading.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = _ROOT / 'paper' / 'figures'

# ── Style ────────────────────────────────────────────────────────────────────
PALETTE = {
    'fedavg_iid_nokd': '#1f77b4',
    'fedavg_iid_kd':   '#9467bd',
}
LABELS = {
    'fedavg_iid_nokd': 'FedAvg IID (no KD)',
    'fedavg_iid_kd':   'FedAvg IID + KD',
}

plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'xtick.labelsize':  9,
    'ytick.labelsize':  9,
    'legend.fontsize':  10,
    'figure.dpi':       150,
})


# ── Log loader ───────────────────────────────────────────────────────────────
def load_fedlog(path: Path, col: str):
    """
    Return list of float values for `col` in federated_log.csv,
    preserving the row order.  Rows where the value is 'nan' or
    non-numeric are skipped.
    """
    values = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if col not in reader.fieldnames:
            return []            # column absent in this log
        for row in reader:
            raw = row[col].strip()
            try:
                v = float(raw)
                if not np.isnan(v):
                    values.append(v)
            except ValueError:
                pass
    return values


def find_logs(pattern: str):
    """Glob for all federated_log.csv files under dirs matching `pattern`."""
    return sorted(_ROOT.glob(f'results/**/{pattern}*/federated_log.csv'))


def load_all_runs(pattern: str, col: str):
    """
    Return a 2-D array (runs × min_rounds) of float values,
    and the list of source paths, for any log file that contains `col`.
    Skips files where the column is absent or yields no usable rows.
    """
    logs = find_logs(pattern)
    all_runs, sources = [], []
    for log in logs:
        vals = load_fedlog(log, col)
        if vals:
            all_runs.append(vals)
            sources.append(log)
    return all_runs, sources


def aggregate(all_runs):
    """Return (rounds_array, mean, std) truncated to the shortest run."""
    min_len = min(len(r) for r in all_runs)
    arr = np.array([r[:min_len] for r in all_runs])
    return np.arange(min_len), arr.mean(axis=0), arr.std(axis=0)


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'  ✓  {path.name}')


# ── Figure 3: convergence_curves.pdf ────────────────────────────────────────
def fig_convergence():
    """
    Source-domain accuracy vs. communication round.
    Only configurations with retained per-round logs are plotted.
    """
    # column written by the training harness for source (PlantVillage) accuracy
    COL = 'mean_train_acc'

    configs = [
        ('fedavg_iid_nokd', 'fedavg_iid_nokd'),
        ('fedavg_iid_kd',   'fedavg_iid_kd'),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = []

    for key, pattern in configs:
        all_runs, sources = load_all_runs(pattern, COL)
        if not all_runs:
            print(f'  [SKIP] {key}: no usable "{COL}" data found', file=sys.stderr)
            continue
        n_runs = len(all_runs)
        rounds, mean, std = aggregate(all_runs)
        # Build legend label: clarify single-run vs. multi-run
        if n_runs == 1:
            legend_label = f'{LABELS[key]} (single run — no std band)'
            linestyle = '--'
        else:
            legend_label = f'{LABELS[key]} ({n_runs} runs, ±1 std)'
            linestyle = '-'
        ax.plot(rounds, mean, marker='o', color=PALETTE[key],
                label=legend_label, linewidth=2, markersize=4,
                markevery=max(1, len(rounds) // 8), linestyle=linestyle)
        # Shading only when more than one run is available
        if n_runs > 1:
            ax.fill_between(rounds, mean - std, mean + std,
                            color=PALETTE[key], alpha=0.15)
        plotted.append(key)
        print(f'  {LABELS[key]}: {n_runs} run(s) → '
              f'{"std band drawn" if n_runs > 1 else "no std band (single run)"}',
              f'| {len(rounds)} rounds recorded')

    if not plotted:
        print('ERROR: no data to plot for convergence_curves.pdf', file=sys.stderr)
        sys.exit(1)

    ax.set_xlabel('Communication Round')
    ax.set_ylabel('Training Accuracy (source domain)')
    ax.set_title('FL Training Convergence — Source Domain (PlantVillage)')
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.legend(loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_ylim(0.5, 1.05)
    fig.tight_layout()
    save(fig, FIGURES_DIR / 'convergence_curves.pdf')


# ── Figure 4: training_loss_curves.pdf ──────────────────────────────────────
def fig_loss():
    """
    Mean training loss vs. communication round.
    Only configurations with retained per-round logs are plotted.
    """
    COL = 'mean_train_loss'

    configs = [
        ('fedavg_iid_nokd', 'fedavg_iid_nokd'),
        ('fedavg_iid_kd',   'fedavg_iid_kd'),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = []

    for key, pattern in configs:
        all_runs, sources = load_all_runs(pattern, COL)
        if not all_runs:
            print(f'  [SKIP] {key}: no usable "{COL}" data found', file=sys.stderr)
            continue
        n_runs = len(all_runs)
        rounds, mean, std = aggregate(all_runs)
        if n_runs == 1:
