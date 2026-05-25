"""
KAGGLE ACCOUNT 3: PHASE 2 KD ABLATION - CELL 2
Run 9 KD configurations (α, τ combinations) × 1 seed
Estimated time: 1-2 hours
"""

import os
os.chdir('/kaggle/working/fed-edge-crop')

# Create Phase 2 runner script
script_code = '''"""Phase 2: KD Ablation - 9 Configurations"""
import json
import itertools
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import copy

current_dir = Path.cwd()
sys.path.insert(0, str(current_dir))

from config.config_loader import load_config
from experiments.experiment_manager import ExperimentRunner
from experiments.experiment_config import ExperimentConfig
from utils.logging_utils import setup_root_logger, get_logger
from utils.reproducibility import set_seeds
from utils.results_manager import create_results_dir, save_json

logger = get_logger(__name__)

class Phase2KDAblationRunner:
    """Run KD ablation with 9 hyperparameter combinations"""
    
    def __init__(self, config_path="config/config.yaml", seed=42):
        self.seed = seed
        self.cfg = load_config(config_path)
        
        results_root = Path(self.cfg["results"]["root"]) / "phase2_kd_ablation"
        results_root.mkdir(parents=True, exist_ok=True)
        setup_root_logger(results_root)
        
        self.results_root = results_root
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "seed": seed,
            "method": "FedAvg non-IID + KD",
            "alpha_values": [0.1, 0.3, 0.5],
            "tau_values": [2, 4, 8],
            "total_configs": 9,
            "configurations": {}
        }
        
        print(f"✅ Phase 2 Runner initialized")
        print(f"   Seed: {seed}")
        print(f"   Results root: {results_root}")
    
    def run_ablation(self):
        """Run all 9 KD configurations"""
        
        alpha_values = [0.1, 0.3, 0.5]
        tau_values = [2, 4, 8]
        
        config_id = 1
        
        for alpha, tau in itertools.product(alpha_values, tau_values):
            is_baseline = (alpha == 0.3 and tau == 4)
            baseline_marker = " [BASELINE]" if is_baseline else ""
            
            print(f"\\n{'='*70}")
            print(f"Config {config_id}/9: α={alpha}, τ={tau}{baseline_marker}")
            print(f"{'='*70}")
            
            config_key = f"config_{config_id:02d}_a{alpha}_t{tau}"
            
            try:
                # Create experiment config
                exp = ExperimentConfig(
                    name=f"kd_ablation_{config_id}",
                    algorithm="fedavg",
                    iid_mode=False,  # non-IID
                    use_kd=True,
                    seed=self.seed,
                    num_rounds=20,
                    local_epochs=5
                )
                
                # Deep copy config to avoid mutation
                cfg_copy = copy.deepcopy(self.cfg)
                
                # Override KD parameters
                cfg_copy["knowledge_distillation"]["alpha"] = alpha
                cfg_copy["knowledge_distillation"]["temperature"] = tau
                
                # Run experiment
                runner = ExperimentRunner(base_config=cfg_copy, results_root=self.results_root)
                results = runner.run_experiment(exp)
                
                # Store results
                self.results["configurations"][config_key] = {
                    "config_id": config_id,
                    "alpha": alpha,
                    "tau": tau,
                    "is_baseline": is_baseline,
                    "source_accuracy": float(results.get("final_source_acc", 0)),
                    "source_f1": 0.0,
                    "target_accuracy": float(results.get("final_target_acc", 0)),
                    "target_f1": float(results.get("final_target_f1", 0)),
                    "num_rounds": int(results.get("num_rounds", 0)),
                    "final_loss": float(results.get("final_mean_loss", 0)),
                    "results_dir": str(results.get("results_dir", ""))
                }
                
                print(f"  ✅ Config {config_id} complete")
                print(f"     Target Acc: {results.get('final_target_acc', 0):.2f}%")
                print(f"     Target F1:  {results.get('final_target_f1', 0):.2f}%")
                
            except Exception as e:
                logger.error(f"Config {config_id} failed: {e}")
                print(f"  ❌ Config {config_id} failed: {str(e)[:50]}")
                self.results["configurations"][config_key] = {
                    "config_id": config_id,
                    "alpha": alpha,
                    "tau": tau,
                    "error": str(e)
                }
            
            config_id += 1
    
    def analyze_results(self):
        """Find best and worst configurations"""
        
        valid_configs = [
            (k, v) for k, v in self.results["configurations"].items()
            if "error" not in v
        ]
        
        if not valid_configs:
            print("❌ No valid results to analyze")
            return
        
        # Best by target F1
        best_config = max(valid_configs, key=lambda x: x[1].get("target_f1", 0))
        worst_config = min(valid_configs, key=lambda x: x[1].get("target_f1", 0))
        
        self.results["analysis"] = {
            "best_config": {
                "key": best_config[0],
                "alpha": best_config[1]["alpha"],
                "tau": best_config[1]["tau"],
                "target_f1": best_config[1]["target_f1"],
                "target_acc": best_config[1]["target_accuracy"]
            },
            "worst_config": {
                "key": worst_config[0],
                "alpha": worst_config[1]["alpha"],
                "tau": worst_config[1]["tau"],
                "target_f1": worst_config[1]["target_f1"],
                "target_acc": worst_config[1]["target_accuracy"]
            }
        }
    
    def save_results(self):
        """Save results"""
        self.analyze_results()
        
        output_file = self.results_root / "phase2_ablation_results.json"
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\\n✅ Results saved to: {output_file}\\n")
        
        # Print summary
        self._print_summary()
    
    def _print_summary(self):
        """Print ablation summary table"""
        
        print("="*100)
        print("PHASE 2 SUMMARY - KD ABLATION RESULTS")
        print("="*100)
        print(f"{'Config':<8} {'α':<6} {'τ':<6} {'Src Acc':<12} {'Tgt Acc':<12} {'Tgt F1':<12}")
        print("-"*100)
        
        for config_key in sorted(self.results["configurations"].keys()):
            cfg = self.results["configurations"][config_key]
            
            if "error" in cfg:
                print(f"{cfg.get('config_id', '?'):<8} {cfg.get('alpha', '?'):<6} {cfg.get('tau', '?'):<6} {'ERROR':<12}")
            else:
                is_baseline = cfg.get("is_baseline", False)
                baseline_marker = " [BL]" if is_baseline else ""
                print(f"{cfg.get('config_id', '?'):<8} {cfg['alpha']:<6} {cfg['tau']:<6} "
                      f"{cfg['source_accuracy']:>10.2f}% {cfg['target_accuracy']:>10.2f}% "
                      f"{cfg['target_f1']:>10.2f}%{baseline_marker}")
        
        print("="*100)
        
        if "analysis" in self.results:
            analysis = self.results["analysis"]
            print(f"\\nBest:  α={analysis['best_config']['alpha']}, τ={analysis['best_config']['tau']} "
                  f"→ Tgt F1={analysis['best_config']['target_f1']:.2f}%")
            print(f"Worst: α={analysis['worst_config']['alpha']}, τ={analysis['worst_config']['tau']} "
                  f"→ Tgt F1={analysis['worst_config']['target_f1']:.2f}%")

if __name__ == "__main__":
    print("\\n" + "="*80)
    print("PHASE 2: KD HYPERPARAMETER ABLATION")
    print("="*80)
    print("Configuration Matrix: 9 runs (α ∈ {0.1, 0.3, 0.5}, τ ∈ {2, 4, 8})")
    print("Method: FedAvg non-IID + KD")
    print("="*80 + "\\n")
    
    runner = Phase2KDAblationRunner(config_path="config/config.yaml", seed=42)
    runner.run_ablation()
    runner.save_results()
    
    print("\\n" + "="*80)
    print("✅ PHASE 2 COMPLETE")
    print("="*80 + "\\n")
'''

# Write script
script_path = 'scripts/phase2_kd_ablation_kaggle.py'
os.makedirs(os.path.dirname(script_path), exist_ok=True)

with open(script_path, 'w') as f:
    f.write(script_code)

print(f"✅ Created: {script_path}")
print(f"✅ Running Phase 2 KD ablation (9 configurations, 1 seed)\n")

# Execute
exec(open(script_path).read())
