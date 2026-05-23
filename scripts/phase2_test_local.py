"""
Test script for Phase 2 local utilities
Tests visualization, LaTeX generation, and analysis with mock data.
No GPU needed.
"""

import json
import tempfile
from pathlib import Path
import sys


def create_mock_phase1_results() -> dict:
    """Create mock Phase 1 results for testing"""
    return {
        "timestamp": "2026-05-23T15:00:00",
        "seeds": [42, 123, 456],
        "methods": {
            "centralized": {
                "seed_results": {
                    "seed_42": {"source_accuracy": 99.78, "target_accuracy": 17.46},
                    "seed_123": {"source_accuracy": 99.85, "target_accuracy": 17.38},
                    "seed_456": {"source_accuracy": 99.71, "target_accuracy": 17.55}
                },
                "statistics": {
                    "source_accuracy": {"mean": 99.78, "std": 0.07},
                    "source_f1": {"mean": 99.64, "std": 0.10},
                    "target_accuracy": {"mean": 17.46, "std": 0.08},
                    "target_f1": {"mean": 12.90, "std": 0.12}
                }
            },
            "fedavg_noniid_nokd": {
                "seed_results": {
                    "seed_42": {"source_accuracy": 92.04, "target_accuracy": 19.44},
                    "seed_123": {"source_accuracy": 91.98, "target_accuracy": 19.38},
                    "seed_456": {"source_accuracy": 92.12, "target_accuracy": 19.51}
                },
                "statistics": {
                    "source_accuracy": {"mean": 92.05, "std": 0.07},
                    "source_f1": {"mean": 83.65, "std": 0.13},
                    "target_accuracy": {"mean": 19.44, "std": 0.07},
                    "target_f1": {"mean": 12.43, "std": 0.05}
                }
            },
            "fedavg_iid_nokd": {
                "seed_results": {
                    "seed_42": {"source_accuracy": 98.92, "target_accuracy": 21.03},
                    "seed_123": {"source_accuracy": 98.75, "target_accuracy": 20.75},
                    "seed_456": {"source_accuracy": 99.10, "target_accuracy": 21.31}
                },
                "statistics": {
                    "source_accuracy": {"mean": 98.92, "std": 0.18},
                    "source_f1": {"mean": 98.49, "std": 0.21},
                    "target_accuracy": {"mean": 21.03, "std": 0.28},
                    "target_f1": {"mean": 14.27, "std": 0.25}
                }
            }
        }
    }


def create_mock_phase2_results() -> dict:
    """Create mock Phase 2 ablation results for testing"""
    configs = []
    config_id = 1
    
    alpha_values = [0.1, 0.3, 0.5]
    tau_values = [2, 4, 8]
    
    for alpha in alpha_values:
        for tau in tau_values:
            is_baseline = (alpha == 0.3 and tau == 4)
            
            # Simulate declining performance as tau increases
            base_acc = 15.0 - (alpha * 2)
            tau_factor = (tau - 2) * 0.3
            
            configs.append({
                f"config_{config_id:02d}_a{alpha}_t{tau}": {
                    "config_id": config_id,
                    "alpha": alpha,
                    "tau": tau,
                    "is_baseline": is_baseline,
                    "source_accuracy": 85.0 - (config_id * 0.5),
                    "source_f1": 74.0 - (config_id * 0.4),
                    "target_accuracy": max(10.0, base_acc - tau_factor),
                    "target_f1": max(6.0, (base_acc - tau_factor) * 0.65),
                    "num_rounds": 20
                }
            })
            config_id += 1
    
    # Merge configs into single dict
    all_configs = {}
    for cfg_dict in configs:
        all_configs.update(cfg_dict)
    
    return {
        "timestamp": "2026-05-23T16:00:00",
        "seed": 42,
        "method": "FedAvg non-IID + KD",
        "alpha_values": alpha_values,
        "tau_values": tau_values,
        "total_configs": 9,
        "configurations": all_configs
    }


def test_phase2_scripts():
    """Test all Phase 2 local scripts with mock data"""
    
    print("\n" + "="*80)
    print("TESTING PHASE 2 LOCAL SCRIPTS")
    print("="*80 + "\n")
    
    # Create temporary directory for test results
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        
        # Setup mock directories
        results_dir = tmppath / "results" / "phase2_kd_ablation"
        results_dir.mkdir(parents=True, exist_ok=True)
        
        phase1_dir = tmppath / "results" / "phase1_reproducibility"
        phase1_dir.mkdir(parents=True, exist_ok=True)
        
        # Create mock results files
        phase1_results = create_mock_phase1_results()
        phase1_file = phase1_dir / "phase1_results.json"
        with open(phase1_file, 'w') as f:
            json.dump(phase1_results, f)
        
        phase2_results = create_mock_phase2_results()
        phase2_file = results_dir / "phase2_ablation_results.json"
        with open(phase2_file, 'w') as f:
            json.dump(phase2_results, f)
        
        print(f"✅ Created mock results in: {tmppath}\n")
        
        # Add scripts dir to path
        sys.path.insert(0, str(Path(__file__).parent))
        
        # Test 1: Visualization
        print("Test 1: Visualization Script")
        print("-" * 80)
        try:
            from phase2_visualize_ablation import plot_ablation_heatmap
            
            # Should work now with mock data
            heatmap = plot_ablation_heatmap(
                str(phase2_file),
                str(results_dir)
            )
            
            if heatmap and Path(heatmap).exists():
                print(f"✅ Heatmap generated: {heatmap}\n")
            else:
                print(f"⚠️  Heatmap file not found\n")
        
        except Exception as e:
            print(f"❌ Visualization test failed: {e}\n")
        
        # Test 2: LaTeX Table Generation
        print("Test 2: LaTeX Table Generation")
        print("-" * 80)
        try:
            from phase2_generate_latex_table import generate_ablation_table_latex
            
            tex_file = generate_ablation_table_latex(
                str(phase2_file),
                str(results_dir)
            )
            
            if tex_file and Path(tex_file).exists():
                with open(tex_file) as f:
                    content = f.read()
                    lines = len(content.split('\n'))
                print(f"✅ LaTeX table generated: {lines} lines\n")
            else:
                print(f"⚠️  LaTeX file not found\n")
        
        except Exception as e:
            print(f"❌ LaTeX generation test failed: {e}\n")
        
        # Test 3: Analysis
        print("Test 3: Analysis Script")
        print("-" * 80)
        try:
            from phase2_analysis import analyze_ablation_vs_baseline
            
            analysis = analyze_ablation_vs_baseline(
                str(phase2_file),
                str(phase1_file),
                str(results_dir)
            )
            
            if analysis and "non_kd_baseline" in analysis:
                print(f"✅ Analysis completed successfully\n")
            else:
                print(f"⚠️  Analysis incomplete\n")
        
        except Exception as e:
            print(f"❌ Analysis test failed: {e}\n")
        
        # Test 4: Aggregation
        print("Test 4: Aggregation Script")
        print("-" * 80)
        try:
            from phase2_aggregate_results import aggregate_phase1_and_phase2
            
            aggregated = aggregate_phase1_and_phase2(
                str(phase1_file),
                str(phase2_file),
                str(tmppath / "results")
            )
            
            if aggregated and "phase1" in aggregated and "phase2" in aggregated:
                print(f"✅ Aggregation completed successfully\n")
            else:
                print(f"⚠️  Aggregation incomplete\n")
        
        except Exception as e:
            print(f"❌ Aggregation test failed: {e}\n")
    
    print("="*80)
    print("✅ TESTING COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    test_phase2_scripts()
