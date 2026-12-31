"""
Phase 2: Analysis - Compare KD ablation results to non-KD baseline
Computes improvement metrics and statistical analysis.
Runs locally - no GPU needed.
"""

import json
from pathlib import Path
from typing import Dict, Tuple


def analyze_ablation_vs_baseline(
    ablation_results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
    baseline_results_file="results/phase1_reproducibility/phase1_results.json",
    output_dir="results/phase2_kd_ablation"
) -> Dict:
    """Compare Phase 2 KD ablation to Phase 1 non-KD baseline"""
    
    ablation_path = Path(ablation_results_file)
    baseline_path = Path(baseline_results_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check files
    if not ablation_path.exists():
        print(f"⚠️  Ablation results not found: {ablation_path}")
        return None
    
    if not baseline_path.exists():
        print(f"⚠️  Baseline results not found: {baseline_path}")
        print("    Phase 1 must be run on Kaggle first")
        return None
    
    print(f"✅ Loading ablation results from: {ablation_path}")
    print(f"✅ Loading baseline results from: {baseline_path}")
    
    with open(ablation_path) as f:
        ablation_data = json.load(f)
    
    with open(baseline_path) as f:
        baseline_data = json.load(f)
    
    # Extract KD baseline config (α=0.3, τ=4)
    kd_baseline_cfg = next(
        (cfg for cfg in ablation_data["configurations"].values()
         if "error" not in cfg and cfg.get("is_baseline", False)),
        None
    )
    
    if not kd_baseline_cfg:
        print("⚠️  KD baseline configuration (α=0.3, τ=4) not found")
        return None
    
    # Extract FedAvg non-IID without KD from Phase 1
    non_kd_baseline = baseline_data["methods"].get("fedavg_noniid_nokd", {}).get("statistics", {})
    
    if not non_kd_baseline:
        print("⚠️  FedAvg non-IID without KD results not found in Phase 1")
        return None
    
    print("\n" + "="*80)
    print("COMPARISON: KD Ablation vs Non-KD Baseline")
    print("="*80 + "\n")
    
    non_kd_tgt_acc = non_kd_baseline.get("target_accuracy", {}).get("mean", 0)
    non_kd_tgt_f1 = non_kd_baseline.get("target_f1", {}).get("mean", 0)
    
    kd_tgt_acc = kd_baseline_cfg["target_accuracy"]
    kd_tgt_f1 = kd_baseline_cfg["target_f1"]
    
    print(f"Non-KD Baseline (FedAvg non-IID):")
    print(f"  Target Accuracy: {non_kd_tgt_acc:.2f}%")
    print(f"  Target F1:       {non_kd_tgt_f1:.2f}%\n")
    
    print(f"KD Baseline (α=0.3, τ=4):")
    print(f"  Target Accuracy: {kd_tgt_acc:.2f}%")
    print(f"  Target F1:       {kd_tgt_f1:.2f}%\n")
    
    acc_gap = kd_tgt_acc - non_kd_tgt_acc
    f1_gap = kd_tgt_f1 - non_kd_tgt_f1
    
    print(f"Gap (KD - Non-KD):")
    print(f"  Accuracy Gap:    {acc_gap:+.2f}% ({'worse' if acc_gap < 0 else 'better'})")
    print(f"  F1 Gap:          {f1_gap:+.2f}% ({'worse' if f1_gap < 0 else 'better'})\n")
    
    # Analyze all configurations
    valid_configs = [cfg for cfg in ablation_data["configurations"].values() if "error" not in cfg]
    
    # Find best KD config
    best_kd_cfg = max(valid_configs, key=lambda x: x["target_f1"])
    worst_kd_cfg = min(valid_configs, key=lambda x: x["target_f1"])
    
    best_vs_non_kd_acc = best_kd_cfg["target_accuracy"] - non_kd_tgt_acc
    best_vs_non_kd_f1 = best_kd_cfg["target_f1"] - non_kd_tgt_f1
    
    print(f"Best KD Config (α={best_kd_cfg['alpha']}, τ={best_kd_cfg['tau']}):")
    print(f"  Target Accuracy: {best_kd_cfg['target_accuracy']:.2f}%")
    print(f"  Target F1:       {best_kd_cfg['target_f1']:.2f}%")
    print(f"  vs Non-KD:       {best_vs_non_kd_acc:+.2f}% Acc, {best_vs_non_kd_f1:+.2f}% F1\n")
    
    print(f"Worst KD Config (α={worst_kd_cfg['alpha']}, τ={worst_kd_cfg['tau']}):")
    print(f"  Target Accuracy: {worst_kd_cfg['target_accuracy']:.2f}%")
    print(f"  Target F1:       {worst_kd_cfg['target_f1']:.2f}%\n")
    
    # Statistical analysis
    all_kd_f1s = [cfg["target_f1"] for cfg in valid_configs]
    min_f1 = min(all_kd_f1s)
    max_f1 = max(all_kd_f1s)
    mean_f1 = sum(all_kd_f1s) / len(all_kd_f1s)
    std_f1 = (sum((x - mean_f1)**2 for x in all_kd_f1s) / len(all_kd_f1s))**0.5
    
    print(f"KD Ablation Statistics (Target F1):")
    print(f"  Min:     {min_f1:.2f}%")
    print(f"  Max:     {max_f1:.2f}%")
    print(f"  Mean:    {mean_f1:.2f}%")
    print(f"  StdDev:  {std_f1:.2f}%")
    print(f"  Range:   {max_f1 - min_f1:.2f}%\n")
    
    print("="*80)
    print("KEY FINDING:")
    print("="*80)
    
    if best_vs_non_kd_f1 < 0:
        print(f"✓ All KD configurations underperform non-KD baseline")
        print(f"✓ Best KD is still {abs(best_vs_non_kd_f1):.2f}% F1 WORSE than non-KD")
        print(f"✓ Hyperparameter tuning CANNOT fix KD's fundamental limitation")
        print(f"✓ This validates the paper's central argument about KD incompatibility")
    else:
        print(f"! Best KD configuration outperforms non-KD by {best_vs_non_kd_f1:.2f}% F1")
        print(f"! This suggests KD may be beneficial with proper tuning")
    
    print("="*80 + "\n")
    
    # Save analysis
    analysis = {
        "non_kd_baseline": {
            "method": "FedAvg non-IID",
            "target_accuracy_mean": non_kd_tgt_acc,
            "target_f1_mean": non_kd_tgt_f1
        },
        "kd_baseline": {
            "alpha": kd_baseline_cfg["alpha"],
            "tau": kd_baseline_cfg["tau"],
            "target_accuracy": kd_tgt_acc,
            "target_f1": kd_tgt_f1,
            "accuracy_gap_vs_non_kd": acc_gap,
            "f1_gap_vs_non_kd": f1_gap
        },
        "best_kd_config": {
            "alpha": best_kd_cfg["alpha"],
            "tau": best_kd_cfg["tau"],
            "target_accuracy": best_kd_cfg["target_accuracy"],
            "target_f1": best_kd_cfg["target_f1"],
            "accuracy_improvement_vs_baseline": best_kd_cfg["target_accuracy"] - kd_tgt_acc,
            "f1_improvement_vs_baseline": best_kd_cfg["target_f1"] - kd_tgt_f1,
            "accuracy_gap_vs_non_kd": best_vs_non_kd_acc,
            "f1_gap_vs_non_kd": best_vs_non_kd_f1
        },
        "kd_ablation_statistics": {
            "min_target_f1": min_f1,
            "max_target_f1": max_f1,
            "mean_target_f1": mean_f1,
            "std_target_f1": std_f1,
            "range_target_f1": max_f1 - min_f1
        }
    }
    
    analysis_file = output_path / "ablation_analysis.json"
    with open(analysis_file, 'w') as f:
        json.dump(analysis, f, indent=2)
    
    print(f"✅ Analysis saved to: {analysis_file}\n")
    
    return analysis


if __name__ == "__main__":
    print("\n" + "="*80)
    print("PHASE 2: ANALYSIS - KD ABLATION VS NON-KD BASELINE")
    print("="*80 + "\n")
    
    analysis = analyze_ablation_vs_baseline()
    
    if analysis:
        print("✅ ANALYSIS COMPLETE")
    else:
        print("⚠️  Analysis could not be completed (missing results)")
    
    print("="*80 + "\n")
