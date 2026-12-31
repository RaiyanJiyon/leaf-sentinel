"""
Phase 2: Visualize KD Ablation Results
Creates heatmaps for target accuracy and F1 across α and τ parameters.
Runs locally - no GPU needed.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys


def plot_ablation_heatmap(results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
                          output_dir="results/phase2_kd_ablation"):
    """Create 3x3 heatmaps for target accuracy and F1"""
    
    results_path = Path(results_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not results_path.exists():
        print(f"⚠️  Results file not found: {results_path}")
        print("    Phase 2 experiments must be run on Kaggle first.")
        return None
    
    print(f"✅ Loading results from: {results_path}")
    
    with open(results_path) as f:
        data = json.load(f)
    
    # Extract unique alpha and tau values
    alpha_values = sorted(set(
        cfg["alpha"] for cfg in data["configurations"].values()
        if "error" not in cfg
    ))
    tau_values = sorted(set(
        cfg["tau"] for cfg in data["configurations"].values()
        if "error" not in cfg
    ))
    
    print(f"   α values: {alpha_values}")
    print(f"   τ values: {tau_values}")
    
    # Create matrices
    tgt_acc_matrix = np.zeros((len(alpha_values), len(tau_values)))
    tgt_f1_matrix = np.zeros((len(alpha_values), len(tau_values)))
    src_acc_matrix = np.zeros((len(alpha_values), len(tau_values)))
    
    for config_key, cfg in data["configurations"].items():
        if "error" in cfg:
            continue
        
        i = alpha_values.index(cfg["alpha"])
        j = tau_values.index(cfg["tau"])
        tgt_acc_matrix[i, j] = cfg["target_accuracy"]
        tgt_f1_matrix[i, j] = cfg["target_f1"]
        src_acc_matrix[i, j] = cfg["source_accuracy"]
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (16, 5)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Source Accuracy heatmap
    sns.heatmap(src_acc_matrix, annot=True, fmt=".2f", cmap="RdYlGn", ax=axes[0],
                xticklabels=tau_values, yticklabels=alpha_values,
                cbar_kws={"label": "Source Accuracy (%)"}, vmin=70, vmax=100)
    axes[0].set_title("Source Accuracy across KD Configurations", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Temperature (τ)", fontsize=11)
    axes[0].set_ylabel("CE Weight (α)", fontsize=11)
    
    # Target Accuracy heatmap
    sns.heatmap(tgt_acc_matrix, annot=True, fmt=".2f", cmap="RdYlGn", ax=axes[1],
                xticklabels=tau_values, yticklabels=alpha_values,
                cbar_kws={"label": "Target Accuracy (%)"}, vmin=10, vmax=20)
    axes[1].set_title("Target Accuracy across KD Configurations", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Temperature (τ)", fontsize=11)
    axes[1].set_ylabel("CE Weight (α)", fontsize=11)
    
    # Target F1 heatmap
    sns.heatmap(tgt_f1_matrix, annot=True, fmt=".2f", cmap="RdYlGn", ax=axes[2],
                xticklabels=tau_values, yticklabels=alpha_values,
                cbar_kws={"label": "Target Macro-F1 (%)"}, vmin=5, vmax=15)
    axes[2].set_title("Target Macro-F1 across KD Configurations", fontsize=12, fontweight='bold')
    axes[2].set_xlabel("Temperature (τ)", fontsize=11)
    axes[2].set_ylabel("CE Weight (α)", fontsize=11)
    
    # Save
    output_file = output_path / "ablation_heatmap.png"
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✅ Heatmap saved to: {output_file}")
    plt.close()
    
    return output_file


def plot_ablation_lineplot(results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
                           output_dir="results/phase2_kd_ablation"):
    """Create line plots showing trends across configurations"""
    
    results_path = Path(results_file)
    output_path = Path(output_dir)
    
    if not results_path.exists():
        print(f"⚠️  Results file not found: {results_path}")
        return None
    
    with open(results_path) as f:
        data = json.load(f)
    
    # Organize by alpha
    alpha_values = sorted(set(cfg["alpha"] for cfg in data["configurations"].values() if "error" not in cfg))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for alpha in alpha_values:
        tau_list = []
        tgt_acc_list = []
        tgt_f1_list = []
        
        for config_key, cfg in sorted(data["configurations"].items()):
            if "error" not in cfg and cfg["alpha"] == alpha:
                tau_list.append(cfg["tau"])
                tgt_acc_list.append(cfg["target_accuracy"])
                tgt_f1_list.append(cfg["target_f1"])
        
        if tau_list:
            # Target Accuracy
            axes[0].plot(tau_list, tgt_acc_list, marker='o', label=f'α={alpha}', linewidth=2, markersize=8)
            # Target F1
            axes[1].plot(tau_list, tgt_f1_list, marker='s', label=f'α={alpha}', linewidth=2, markersize=8)
    
    # Target Accuracy plot
    axes[0].set_title("Target Accuracy vs Temperature", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Temperature (τ)", fontsize=11)
    axes[0].set_ylabel("Target Accuracy (%)", fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks([2, 4, 8])
    
    # Target F1 plot
    axes[1].set_title("Target Macro-F1 vs Temperature", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Temperature (τ)", fontsize=11)
    axes[1].set_ylabel("Target Macro-F1 (%)", fontsize=11)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks([2, 4, 8])
    
    # Save
    output_file = output_path / "ablation_lineplot.png"
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Line plot saved to: {output_file}")
    plt.close()
    
    return output_file


if __name__ == "__main__":
    print("\n" + "="*80)
    print("PHASE 2: VISUALIZE KD ABLATION RESULTS")
    print("="*80 + "\n")
    
    heatmap_file = plot_ablation_heatmap()
    lineplot_file = plot_ablation_lineplot()
    
    print("\n" + "="*80)
    print("✅ VISUALIZATION COMPLETE")
    print("="*80 + "\n")
