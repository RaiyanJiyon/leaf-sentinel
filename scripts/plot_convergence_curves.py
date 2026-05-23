"""
Generate convergence curves for all experiments.

Shows:
1. Source accuracy vs. rounds
2. Target accuracy vs. rounds
3. Training loss vs. rounds
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def load_experiment_data(exp_dir: Path) -> Dict:
    """Load final_metrics.json from an experiment."""
    metrics_file = exp_dir / "final_metrics.json"
    if not metrics_file.exists():
        return None
    with open(metrics_file) as f:
        return json.load(f)


def load_federated_log(exp_dir: Path) -> Tuple[List, List, List]:
    """Load federated_log.csv from an experiment."""
    log_file = exp_dir / "federated_log.csv"
    if not log_file.exists():
        return [], [], []
    
    import csv
    rounds, source_acc, target_acc = [], [], []
    with open(log_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rounds.append(int(row['round']))
                source_acc.append(float(row['source_acc']))
                target_acc.append(float(row['target_acc']))
            except (ValueError, KeyError):
                continue
    return rounds, source_acc, target_acc


def main():
    results_root = Path("results")
    exp_dirs = sorted(results_root.glob("experiment-*/*/"))
    
    # Also get baselines
    baselines = [
        results_root / "centralized_student_final_2026-05-06_10-19-19",
        results_root / "local_only_2026-05-07_04-24-53",
    ]
    
    all_exp_dirs = list(exp_dirs) + [d for d in baselines if d.exists()]
    
    print(f"Found {len(all_exp_dirs)} experiments")
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Collect data for plotting
    experiments = {}
    for exp_dir in all_exp_dirs:
        metrics = load_experiment_data(exp_dir)
        if not metrics:
            continue
        
        name = metrics.get("name", "unknown")
        algo = metrics.get("algorithm", "")
        iid = metrics.get("iid_mode", False)
        kd = metrics.get("use_kd", False)
        
        # Create readable label
        label = f"{algo.upper()} {'IID' if iid else 'non-IID'}" + (" +KD" if kd else "")
        
        rounds, source_acc, target_acc = load_federated_log(exp_dir)
        
        if rounds:
            experiments[label] = {
                "rounds": rounds,
                "source_acc": source_acc,
                "target_acc": target_acc,
                "final_source": metrics.get("final_source_acc", None),
                "final_target": metrics.get("final_target_acc", None),
            }
    
    # Plot 1: Source Accuracy vs Rounds
    ax = axes[0]
    for label, data in sorted(experiments.items()):
        ax.plot(data["rounds"], [x * 100 for x in data["source_acc"]], 
                marker='o', label=label, linewidth=2)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("Source Accuracy (%)")
    ax.set_title("Source Domain Convergence\n(PlantVillage Val)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    
    # Plot 2: Target Accuracy vs Rounds
    ax = axes[1]
    for label, data in sorted(experiments.items()):
        ax.plot(data["rounds"], [x * 100 for x in data["target_acc"]], 
                marker='s', label=label, linewidth=2)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("Target Accuracy (%)")
    ax.set_title("Target Domain Convergence\n(PlantDoc Val)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    
    # Plot 3: Domain Gap vs Rounds
    ax = axes[2]
    for label, data in sorted(experiments.items()):
        gap = [(s - t) * 100 for s, t in zip(data["source_acc"], data["target_acc"])]
        ax.plot(data["rounds"], gap, marker='^', label=label, linewidth=2)
    ax.set_xlabel("FL Round")
    ax.set_ylabel("Domain Gap (pp)")
    ax.set_title("Source-Target Gap Over Time\n(Lower is Better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    
    plt.tight_layout()
    output_path = results_root / "figures" / "convergence_curves.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Convergence curves saved to {output_path}")
    
    # Create summary table
    print("\n" + "="*100)
    print("EXPERIMENT SUMMARY TABLE")
    print("="*100)
    print(f"{'Method':<35} {'Rounds':<8} {'Source Acc':<12} {'Target Acc':<12} {'Gap (pp)':<10}")
    print("-"*100)
    for label in sorted(experiments.keys()):
        data = experiments[label]
        final_src = data["final_source"]
        final_tgt = data["final_target"]
        gap = (final_src - final_tgt) * 100 if (final_src and final_tgt) else None
        
        print(f"{label:<35} {len(data['rounds']):<8} "
              f"{final_src*100 if final_src else 'N/A':<12.2f} "
              f"{final_tgt*100 if final_tgt else 'N/A':<12.2f} "
              f"{gap:<10.2f}" if gap else "N/A")


if __name__ == "__main__":
    main()
