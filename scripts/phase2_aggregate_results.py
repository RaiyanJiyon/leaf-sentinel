"""
Phase 2: Aggregate Results - Combine Phase 1 and Phase 2 results
Creates master results file with all data for paper integration.
Runs locally - no GPU needed.
"""

import json
from pathlib import Path
from typing import Dict, Any


def aggregate_phase1_and_phase2(
    phase1_results_file="results/phase1_reproducibility/phase1_results.json",
    phase2_results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
    output_dir="results"
) -> Dict[str, Any]:
    """Aggregate Phase 1 and Phase 2 results into single master file"""
    
    phase1_path = Path(phase1_results_file)
    phase2_path = Path(phase2_results_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print("PHASE 1-2: AGGREGATE RESULTS")
    print("="*80 + "\n")
    
    # Check Phase 1
    if phase1_path.exists():
        print(f"✅ Loading Phase 1 results from: {phase1_path}")
        with open(phase1_path) as f:
            phase1_data = json.load(f)
    else:
        print(f"⚠️  Phase 1 results not found: {phase1_path}")
        phase1_data = None
    
    # Check Phase 2
    if phase2_path.exists():
        print(f"✅ Loading Phase 2 results from: {phase2_path}")
        with open(phase2_path) as f:
            phase2_data = json.load(f)
    else:
        print(f"⚠️  Phase 2 results not found: {phase2_path}")
        phase2_data = None
    
    if not phase1_data and not phase2_data:
        print("❌ No results found. Please run Phases 1 and 2 first.")
        return None
    
    # Aggregate
    aggregated = {
        "timestamp": phase1_data.get("timestamp") if phase1_data else phase2_data.get("timestamp"),
        "phase1": phase1_data if phase1_data else None,
        "phase2": phase2_data if phase2_data else None,
        "summary": {}
    }
    
    # Phase 1 Summary
    if phase1_data:
        print("\nPhase 1 Summary:")
        print("-" * 80)
        
        for method, method_data in phase1_data.get("methods", {}).items():
            if "statistics" in method_data:
                stats = method_data["statistics"]
                print(f"  {method:<30} | "
                      f"Tgt Acc: {stats['target_accuracy']['mean']:.2f}±{stats['target_accuracy']['std']:.2f}% | "
                      f"Tgt F1: {stats['target_f1']['mean']:.2f}±{stats['target_f1']['std']:.2f}%")
        
        aggregated["summary"]["phase1"] = {
            "num_methods": len(phase1_data.get("methods", {})),
            "seeds": phase1_data.get("seeds", []),
            "timestamp": phase1_data.get("timestamp")
        }
    
    # Phase 2 Summary
    if phase2_data:
        print("\nPhase 2 Summary:")
        print("-" * 80)
        
        valid_configs = [cfg for cfg in phase2_data.get("configurations", {}).values() if "error" not in cfg]
        print(f"  Configurations run: {len(valid_configs)}/9")
        
        target_f1_values = [cfg["target_f1"] for cfg in valid_configs]
        if target_f1_values:
            print(f"  Target F1 range: {min(target_f1_values):.2f}% - {max(target_f1_values):.2f}%")
            print(f"  Target F1 mean: {sum(target_f1_values)/len(target_f1_values):.2f}%")
        
        aggregated["summary"]["phase2"] = {
            "num_configurations": len(valid_configs),
            "method": phase2_data.get("method", ""),
            "alpha_values": phase2_data.get("alpha_values", []),
            "tau_values": phase2_data.get("tau_values", []),
            "timestamp": phase2_data.get("timestamp")
        }
    
    # Save aggregated results
    aggregated_file = output_path / "combined_results_phase1_phase2.json"
    with open(aggregated_file, 'w') as f:
        json.dump(aggregated, f, indent=2)
    
    print(f"\n✅ Aggregated results saved to: {aggregated_file}")
    
    return aggregated


def create_paper_results_summary(
    phase1_results_file="results/phase1_reproducibility/phase1_results.json",
    phase2_results_file="results/phase2_kd_ablation/phase2_ablation_results.json",
    output_dir="results"
) -> Dict[str, Any]:
    """Create summary optimized for paper tables"""
    
    phase1_path = Path(phase1_results_file)
    phase2_path = Path(phase2_results_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not phase1_path.exists() or not phase2_path.exists():
        print("⚠️  Cannot create paper summary - Phase 1 or Phase 2 results missing")
        return None
    
    with open(phase1_path) as f:
        phase1_data = json.load(f)
    
    with open(phase2_path) as f:
        phase2_data = json.load(f)
    
    # Create Table I format (7 methods with mean ± std)
    table_i_data = []
    
    for method, method_data in phase1_data.get("methods", {}).items():
        if "statistics" in method_data:
            stats = method_data["statistics"]
            
            # Format: "mean±std"
            src_acc = f"{stats['source_accuracy']['mean']:.2f}±{stats['source_accuracy']['std']:.2f}"
            tgt_acc = f"{stats['target_accuracy']['mean']:.2f}±{stats['target_accuracy']['std']:.2f}"
            
            table_i_data.append({
                "method": method,
                "source_accuracy": src_acc,
                "target_accuracy": tgt_acc,
                "source_accuracy_mean": stats['source_accuracy']['mean'],
                "target_accuracy_mean": stats['target_accuracy']['mean']
            })
    
    # Create Table II format (KD ablation - best from each α)
    table_ii_data = {}
    
    for config_key, cfg in phase2_data.get("configurations", {}).items():
        if "error" not in cfg:
            alpha = cfg["alpha"]
            
            if alpha not in table_ii_data:
                table_ii_data[alpha] = []
            
            table_ii_data[alpha].append({
                "tau": cfg["tau"],
                "target_accuracy": cfg["target_accuracy"],
                "target_f1": cfg["target_f1"]
            })
    
    # For each α, find best by F1
    table_ii_summary = []
    for alpha in sorted(table_ii_data.keys()):
        best_config = max(table_ii_data[alpha], key=lambda x: x["target_f1"])
        table_ii_summary.append({
            "alpha": alpha,
            "tau": best_config["tau"],
            "target_accuracy": best_config["target_accuracy"],
            "target_f1": best_config["target_f1"]
        })
    
    summary = {
        "timestamp": phase1_data.get("timestamp"),
        "paper_tables": {
            "table_i_methods": table_i_data,
            "table_ii_kd_ablation": table_ii_summary
        },
        "key_findings": {
            "best_method": max(table_i_data, key=lambda x: x["target_accuracy_mean"]),
            "worst_method": min(table_i_data, key=lambda x: x["target_accuracy_mean"]),
            "kd_improvement": None  # Will be calculated if Phase 1 vs 2 comparison exists
        }
    }
    
    # Calculate KD improvement
    fedavg_noniid_nokd = next((m for m in table_i_data if m["method"] == "fedavg_noniid_nokd"), None)
    if fedavg_noniid_nokd and table_ii_summary:
        best_kd = max(table_ii_summary, key=lambda x: x["target_f1"])
        summary["key_findings"]["kd_improvement"] = {
            "non_kd_target_acc": fedavg_noniid_nokd["target_accuracy"],
            "best_kd_target_acc": f"{best_kd['target_accuracy']:.2f}",
            "difference": best_kd["target_accuracy"] - fedavg_noniid_nokd["target_accuracy_mean"]
        }
    
    # Save summary
    summary_file = output_path / "paper_results_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✅ Paper results summary saved to: {summary_file}")
    
    return summary


if __name__ == "__main__":
    print("\n" + "="*80)
    print("PHASE 1-2: RESULTS AGGREGATION")
    print("="*80)
    
    aggregated = aggregate_phase1_and_phase2()
    summary = create_paper_results_summary()
    
    print("\n" + "="*80)
    print("✅ AGGREGATION COMPLETE")
    print("="*80 + "\n")
