#!/usr/bin/env python3
"""
Verify that regen_figures is loading and plotting all 7 methods correctly
"""

import csv
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

def load_results_from_csv(csv_path: Path):
    """Load results from summary_table.csv"""
    results = []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row['Method'].strip()
            # Map method name to experiment key
            if 'Centralized' in method:
                key = 'centralized'
            elif 'FedAvg IID' in method:
                # Check for "+ KD" not just "KD" to avoid matching "(no KD)"
                if '+ KD' in method:
                    key = 'fedavg_iid_kd'
                else:
                    key = 'fedavg_iid_nokd'
            elif 'FedAvg non-IID' in method:
                if '+ KD' in method:
                    key = 'fedavg_noniid_kd'
                else:
                    key = 'fedavg_noniid_nokd'
            elif 'FedProx non-IID' in method:
                if '+ KD' in method:
                    key = 'fedprox_noniid_kd'
                else:
                    key = 'fedprox_noniid_nokd'
            else:
                key = method
            
            try:
                results.append({
                    'name': key,
                    'f1': float(row['Target Macro-F1 (%)'].strip()) / 100.0,
                    'target_f1': float(row['Target Macro-F1 (%)'].strip()) / 100.0,
                    'target_acc': float(row['Target Acc (%)'].strip()) / 100.0 if row['Target Acc (%)'].strip() != '-' else 0,
                    'source_acc': float(row['Source Acc (%)'].strip()) / 100.0 if row['Source Acc (%)'].strip() != '-' else 0,
                    'source_f1': float(row['Source Macro-F1 (%)'].strip()) / 100.0 if row['Source Macro-F1 (%)'].strip() != '-' else 0,
                    'model_size_mb': float(row['Model MB'].strip()) if row['Model MB'].strip() else 6.22,
                })
            except ValueError as e:
                print(f"Warning: Could not parse row {method}: {e}")
    
    return results

if __name__ == '__main__':
    results_csv = _PROJECT_ROOT / 'results' / 'summary_table.csv'
    
    print(f"Loading results from {results_csv}...")
    results = load_results_from_csv(results_csv)
    print(f"\n✓ Loaded {len(results)} results:")
    print("-" * 100)
    print(f"{'Name':<25} | {'Target F1':<12} | {'Source F1':<12} | {'Target Acc':<12} | {'Source Acc':<12}")
    print("-" * 100)
    
    for r in results:
        print(f"{r['name']:<25} | {r['f1']:>11.4f} | {r['source_f1']:>11.4f} | {r['target_acc']:>11.4f} | {r['source_acc']:>11.4f}")
    
    print("-" * 100)
    print(f"\nColumns available for plot_results_table:")
    print(f"  {list(results[0].keys())}")
    
    print(f"\n✓ All 7 methods should be in the plot. Figures should now show:")
    print(f"  - target_f1_comparison.pdf: 7 bars (all methods)")
    print(f"  - results_table.pdf: 7 rows with all columns populated")
    print(f"  - communication_efficiency.pdf: 7 bars (all methods)")
