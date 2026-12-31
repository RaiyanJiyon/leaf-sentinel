"""
Phase 2: Generate LaTeX Tables for Paper
Creates formatted LaTeX tables from ablation results.
Runs locally - no GPU needed.
"""

import json
from pathlib import Path
import pandas as pd


def generate_ablation_table_latex(results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
                                   output_dir="results/phase2_kd_ablation"):
    """Generate LaTeX table from ablation results"""
    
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
    
    # Create DataFrame
    rows = []
    for config_key in sorted(data["configurations"].keys()):
        cfg = data["configurations"][config_key]
        
        if "error" in cfg:
            rows.append({
                "Config": cfg["config_id"],
                "α": cfg["alpha"],
                "τ": cfg["tau"],
                "Src Acc": "ERROR",
                "Src F1": "ERROR",
                "Tgt Acc": "ERROR",
                "Tgt F1": "ERROR",
                "Rounds": "—"
            })
        else:
            is_baseline = cfg.get("is_baseline", False)
            baseline_marker = "$^*$" if is_baseline else ""
            
            rows.append({
                "Config": cfg["config_id"],
                "α": f"{cfg['alpha']}{baseline_marker}",
                "τ": f"{cfg['tau']}{baseline_marker}",
                "Src Acc": f"{cfg['source_accuracy']:.2f}",
                "Src F1": f"{cfg['source_f1']:.2f}",
                "Tgt Acc": f"{cfg['target_accuracy']:.2f}",
                "Tgt F1": f"{cfg['target_f1']:.2f}",
                "Rounds": cfg["num_rounds"]
            })
    
    df = pd.DataFrame(rows)
    
    # Generate LaTeX table
    latex_table = df.to_latex(
        index=False,
        escape=False,
        float_format=lambda x: f'{x:.2f}' if isinstance(x, float) else str(x)
    )
    
    # Save LaTeX table
    tex_file = output_path / "kd_ablation_table.tex"
    with open(tex_file, 'w') as f:
        f.write("% KD Ablation Table - Copy into paper\n")
        f.write("% Note: $^*$ marks baseline configuration (α=0.3, τ=4)\n\n")
        f.write(latex_table)
    
    print(f"✅ LaTeX table saved to: {tex_file}")
    
    # Also save as plain text
    txt_file = output_path / "kd_ablation_table.txt"
    with open(txt_file, 'w') as f:
        f.write(df.to_string(index=False))
    
    print(f"✅ Text table saved to: {txt_file}")
    
    return tex_file


def generate_ablation_summary(results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
                               output_dir="results/phase2_kd_ablation"):
    """Generate summary statistics from ablation results"""
    
    results_path = Path(results_file)
    output_path = Path(output_dir)
    
    if not results_path.exists():
        print(f"⚠️  Results file not found: {results_path}")
        return None
    
    with open(results_path) as f:
        data = json.load(f)
    
    # Extract valid configs
    valid_configs = [cfg for cfg in data["configurations"].values() if "error" not in cfg]
    
    if not valid_configs:
        print("❌ No valid configurations found")
        return None
    
    # Compute statistics
    src_accs = [cfg["source_accuracy"] for cfg in valid_configs]
    tgt_accs = [cfg["target_accuracy"] for cfg in valid_configs]
    tgt_f1s = [cfg["target_f1"] for cfg in valid_configs]
    
    # Find baseline
    baseline_cfg = next((cfg for cfg in valid_configs if cfg.get("is_baseline", False)), None)
    
    # Find best and worst
    best_by_f1 = max(valid_configs, key=lambda x: x["target_f1"])
    worst_by_f1 = min(valid_configs, key=lambda x: x["target_f1"])
    
    summary = {
        "num_configurations": len(valid_configs),
        "source_accuracy": {
            "min": min(src_accs),
            "max": max(src_accs),
            "mean": sum(src_accs) / len(src_accs),
            "std": (sum((x - sum(src_accs)/len(src_accs))**2 for x in src_accs) / len(src_accs))**0.5
        },
        "target_accuracy": {
            "min": min(tgt_accs),
            "max": max(tgt_accs),
            "mean": sum(tgt_accs) / len(tgt_accs),
            "std": (sum((x - sum(tgt_accs)/len(tgt_accs))**2 for x in tgt_accs) / len(tgt_accs))**0.5
        },
        "target_f1": {
            "min": min(tgt_f1s),
            "max": max(tgt_f1s),
            "mean": sum(tgt_f1s) / len(tgt_f1s),
            "std": (sum((x - sum(tgt_f1s)/len(tgt_f1s))**2 for x in tgt_f1s) / len(tgt_f1s))**0.5
        },
        "baseline": {
            "alpha": baseline_cfg["alpha"] if baseline_cfg else None,
            "tau": baseline_cfg["tau"] if baseline_cfg else None,
            "source_accuracy": baseline_cfg["source_accuracy"] if baseline_cfg else None,
            "target_accuracy": baseline_cfg["target_accuracy"] if baseline_cfg else None,
            "target_f1": baseline_cfg["target_f1"] if baseline_cfg else None
        },
        "best_by_f1": {
            "alpha": best_by_f1["alpha"],
            "tau": best_by_f1["tau"],
            "target_f1": best_by_f1["target_f1"],
            "target_accuracy": best_by_f1["target_accuracy"]
        },
        "worst_by_f1": {
            "alpha": worst_by_f1["alpha"],
            "tau": worst_by_f1["tau"],
            "target_f1": worst_by_f1["target_f1"],
            "target_accuracy": worst_by_f1["target_accuracy"]
        }
    }
    
    # Save summary
    summary_file = output_path / "ablation_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✅ Summary saved to: {summary_file}")
    
    return summary


if __name__ == "__main__":
    print("\n" + "="*80)
    print("PHASE 2: GENERATE LATEX TABLES")
    print("="*80 + "\n")
    
    tex_file = generate_ablation_table_latex()
    summary = generate_ablation_summary()
    
    if summary:
        print("\n" + "="*80)
        print("ABLATION SUMMARY")
        print("="*80)
        print(f"Configurations: {summary['num_configurations']}")
        print(f"\nTarget F1 Range: {summary['target_f1']['min']:.2f}% - {summary['target_f1']['max']:.2f}%")
        print(f"Target F1 Mean:  {summary['target_f1']['mean']:.2f}% ± {summary['target_f1']['std']:.2f}%")
        print(f"\nBaseline (α=0.3, τ=4):    Tgt F1 = {summary['baseline']['target_f1']:.2f}%")
        print(f"Best (α={summary['best_by_f1']['alpha']}, τ={summary['best_by_f1']['tau']}):   Tgt F1 = {summary['best_by_f1']['target_f1']:.2f}%")
        print(f"Worst (α={summary['worst_by_f1']['alpha']}, τ={summary['worst_by_f1']['tau']}):  Tgt F1 = {summary['worst_by_f1']['target_f1']:.2f}%")
        print(f"\nConclusion: Max improvement = {summary['best_by_f1']['target_f1'] - summary['baseline']['target_f1']:.2f}% F1")
    
    print("\n" + "="*80)
    print("✅ LATEX GENERATION COMPLETE")
    print("="*80 + "\n")
