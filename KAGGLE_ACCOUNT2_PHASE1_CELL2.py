"""
KAGGLE ACCOUNT 2: PHASE 1 CONTINUATION - CELL 2
Run federated experiments (Methods 2-7, all 3 seeds = 18 runs)
Estimated time: 10-11 hours
"""

import os
os.chdir('/kaggle/working/fed-edge-crop')

# Create Phase 1 runner script optimized for remaining methods
script_code = '''"""Phase 1: Complete Federated Experiments (Methods 2-7, All Seeds)"""
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

current_dir = Path.cwd()
sys.path.insert(0, str(current_dir))

from config.config_loader import load_config, get_data_root
from experiments.experiment_manager import ExperimentRunner
from experiments.experiment_config import EXPERIMENT_SUITE, ExperimentConfig
from utils.logging_utils import setup_root_logger, get_logger
from utils.reproducibility import set_seeds
from utils.results_manager import create_results_dir, save_json

logger = get_logger(__name__)

class Phase1FederatedRunner:
    """Run federated experiments (Methods 2-7, all seeds)"""
    
    def __init__(self, config_path="config/config.yaml", seeds=[42, 123, 456]):
        self.seeds = seeds
        self.cfg = load_config(config_path)
        
        results_root = Path(self.cfg["results"]["root"]) / "phase1_reproducibility"
        results_root.mkdir(parents=True, exist_ok=True)
        setup_root_logger(results_root)
        
        self.results_root = results_root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✅ Using device: {self.device}")
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "seeds": seeds,
            "methods": {}
        }
    
    def train_federated(self, exp_config, seed):
        """Run federated experiment"""
        set_seeds(seed)
        
        try:
            exp = ExperimentConfig(
                name=exp_config.name,
                algorithm=exp_config.algorithm,
                iid_mode=exp_config.iid_mode,
                use_kd=exp_config.use_kd,
                seed=seed,
                num_rounds=20,
                local_epochs=5
            )
            
            runner = ExperimentRunner(base_config=self.cfg, results_root=self.results_root)
            results = runner.run_experiment(exp)
            
            return {
                "source_accuracy": float(results.get("final_source_acc", 0)),
                "source_f1": 0.0,
                "target_accuracy": float(results.get("final_target_acc", 0)),
                "target_f1": float(results.get("final_target_f1", 0)),
                "final_loss": float(results.get("final_mean_loss", 0)),
                "convergence_rounds": int(results.get("num_rounds", 0))
            }
        
        except Exception as e:
            logger.error(f"Federated training failed: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}
    
    def run_all_federated(self):
        """Run all 6 federated methods with all seeds"""
        
        all_federated_methods = [e for e in EXPERIMENT_SUITE]
        
        for method_idx, method_config in enumerate(all_federated_methods, 1):
            method_name = method_config.name
            print(f"\\n{'#'*70}")
            print(f"# Method {method_idx+1}/7: {method_name}")
            print(f"{'#'*70}")
            
            self.results["methods"][method_name] = {"seed_results": {}}
            
            for seed_idx, seed in enumerate(self.seeds, 1):
                print(f"\\n  [Seed {seed_idx}/{len(self.seeds)}] seed={seed}...")
                
                try:
                    run_result = self.train_federated(method_config, seed)
                    
                    self.results["methods"][method_name]["seed_results"][f"seed_{seed}"] = run_result
                    
                    if "error" not in run_result:
                        print(f"  ✅ seed={seed} done: Tgt Acc={run_result['target_accuracy']:.2f}%")
                    else:
                        print(f"  ⚠️ seed={seed} error: {run_result['error'][:50]}")
                
                except Exception as e:
                    print(f"  ❌ seed={seed} failed: {str(e)[:50]}")
                    self.results["methods"][method_name]["seed_results"][f"seed_{seed}"] = {"error": str(e)}
    
    def compute_stats(self):
        """Compute statistics"""
        
        for method, method_data in self.results["methods"].items():
            seed_results = method_data["seed_results"]
            
            tgt_accs = [r["target_accuracy"] for r in seed_results.values() if "error" not in r]
            tgt_f1s = [r["target_f1"] for r in seed_results.values() if "error" not in r]
            
            if tgt_accs:
                method_data["statistics"] = {
                    "target_accuracy": {"mean": float(np.mean(tgt_accs)), "std": float(np.std(tgt_accs))},
                    "target_f1": {"mean": float(np.mean(tgt_f1s)) if tgt_f1s else 0, "std": float(np.std(tgt_f1s)) if tgt_f1s else 0}
                }
    
    def save_results(self):
        """Save results"""
        self.compute_stats()
        
        output_file = self.results_root / "phase1_federated_results.json"
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\\n✅ Results saved to: {output_file}\\n")
        
        print("="*80)
        print("PHASE 1 FEDERATED SUMMARY")
        print("="*80)
        print(f"{'Method':<30} {'Target Acc':<20}")
        print("-"*80)
        
        for method, method_data in self.results["methods"].items():
            if "statistics" in method_data:
                stats = method_data["statistics"]
                acc = stats['target_accuracy']
                print(f"{method:<30} {acc['mean']:>10.2f}±{acc['std']:.2f}%")
        
        print("="*80)

if __name__ == "__main__":
    print("\\n" + "="*80)
    print("PHASE 1 ACCOUNT 2: FEDERATED EXPERIMENTS ONLY")
    print("="*80)
    print("Methods: 6 Federated (FedAvg IID, FedAvg non-IID, FedProx, + KD variants)")
    print("Seeds: [42, 123, 456]")
    print("Total Runs: 18")
    print("="*80 + "\\n")
    
    runner = Phase1FederatedRunner(config_path="config/config.yaml", seeds=[42, 123, 456])
    runner.run_all_federated()
    runner.save_results()
    
    print("\\n" + "="*80)
    print("✅ PHASE 1 FEDERATED COMPLETE")
    print("="*80 + "\\n")
'''

# Write script
script_path = 'scripts/phase1_federated_only.py'
os.makedirs(os.path.dirname(script_path), exist_ok=True)

with open(script_path, 'w') as f:
    f.write(script_code)

print(f"✅ Created: {script_path}")
print(f"✅ Running Phase 1 federated experiments (Methods 2-7, all seeds)\n")

# Execute
exec(open(script_path).read())
