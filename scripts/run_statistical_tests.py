#!/usr/bin/env python3
"""
Compute paired t-tests on the 5-seed target F1 and target accuracy results
and print the results for updating paper/main.tex.
"""

import json
from pathlib import Path
from scipy import stats

def main():
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    
    raw_results_path = results_dir / "multiseed_raw_results.json"
    if not raw_results_path.exists():
        print(f"Error: {raw_results_path} does not exist.")
        return
        
    with open(raw_results_path) as f:
        data = json.load(f)
        
    # Pairs to test
    pairs = [
        ("fedavg_noniid_nokd", "fedavg_noniid_kd", "FedAvg non-IID vs FedAvg non-IID + KD"),
        ("fedprox_noniid_nokd", "fedprox_noniid_kd", "FedProx non-IID vs FedProx non-IID + KD"),
        ("fedavg_iid_nokd", "fedavg_iid_kd", "FedAvg IID vs FedAvg IID + KD")
    ]
    
    print("=" * 80)
    print("PAIRED T-TESTS ON TARGET F1 OVER 5 SEEDS")
    print("=" * 80)
    
    for m1, m2, label in pairs:
        r1 = data[m1]["runs"]["tgt_f1"]
        r2 = data[m2]["runs"]["tgt_f1"]
        
        t_stat, p_val = stats.ttest_rel(r1, r2)
        print(f"{label}:")
        print(f"  Method 1 target F1s: {[round(v*100, 2) for v in r1]}")
        print(f"  Method 2 target F1s: {[round(v*100, 2) for v in r2]}")
        print(f"  t-statistic: {t_stat:.4f}")
        print(f"  p-value:     {p_val:.6f}")
        print("-" * 80)

    print("\n" + "=" * 80)
    print("PAIRED T-TESTS ON TARGET ACCURACY OVER 5 SEEDS")
    print("=" * 80)
    
    for m1, m2, label in pairs:
        r1 = data[m1]["runs"]["tgt_acc"]
        r2 = data[m2]["runs"]["tgt_acc"]
        
        t_stat, p_val = stats.ttest_rel(r1, r2)
        print(f"{label}:")
        print(f"  Method 1 target Accs: {[round(v*100, 2) for v in r1]}")
        print(f"  Method 2 target Accs: {[round(v*100, 2) for v in r2]}")
        print(f"  t-statistic: {t_stat:.4f}")
        print(f"  p-value:     {p_val:.6f}")
        print("-" * 80)

if __name__ == "__main__":
    main()
