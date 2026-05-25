#!/usr/bin/env python3
"""
Phase 1: Multi-Seed Reproducibility Runner
==========================================
Runs all 7 FL methods with 3 random seeds (21 total configurations)
to establish mean ± std reproducibility statistics for IEEE submission.

Usage (on Kaggle):
    %cd /kaggle/working/fed-edge-crop
    !python scripts/phase1_reproducibility.py
"""

import json
import random
import numpy as np
import torch
from datetime import datetime
from pathlib import Path
import sys

# Add project to path
sys.path.insert(0, '/kaggle/working/fed-edge-crop')

from config.config_loader import load_config
from core.federated_training import FederatedTrainer
from core.federated_client import FederatedClient
from data.data_splitter import stratified_split, create_non_iid_partitions
from data.dataset_loaders import load_plantvillage, load_plantdoc
from models.model_factory import create_model
from utils.reproducibility import set_seed
from evaluation.metrics import compute_metrics
from utils.results_manager import ResultsManager


class Phase1ReproducibilityRunner:
    """Runs Phase 1 multi-seed reproducibility experiments"""
    
    def __init__(self, output_dir="results/phase1_reproducibility"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.seeds = [42, 123, 456]
        self.methods = [
            "centralized",
            "fedavg_iid",
            "fedavg_non_iid",
            "fedprox_non_iid",
            "fedavg_iid_kd",
            "fedavg_non_iid_kd",
            "fedprox_non_iid_kd"
        ]
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "seeds": self.seeds,
            "methods": {}
        }
        
    def set_seed(self, seed):
        """Set all random seeds for reproducibility"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    def run_method(self, method, seed, train_data, val_data, test_source, test_target):
        """Run single method with specified seed"""
        print(f"\n{'='*70}")
        print(f"Running: {method} | Seed: {seed}")
        print(f"{'='*70}")
        
        self.set_seed(seed)
        
        # Initialize results tracking
        results_manager = ResultsManager(
            exp_name=f"{method}_seed{seed}",
            root_dir=self.output_dir
        )
        
        # Load data
        plantvillage = load_plantvillage()
        plantdoc = load_plantdoc()
        
        # Split data
        if "non_iid" in method:
            client_partitions = create_non_iid_partitions(
                train_data=train_data,
                num_clients=10,
                dirichlet_alpha=0.5,
                seed=seed
            )
            is_iid = False
        else:
            client_partitions = create_non_iid_partitions(
                train_data=train_data,
                num_clients=10,
                dirichlet_alpha=1.0,  # IID
                seed=seed
            )
            is_iid = True
        
        # Determine if KD should be used
        use_kd = "kd" in method
        
        # Determine algorithm
        if "fedprox" in method:
            algo = "fedprox"
        else:
            algo = "fedavg"
        
        if method == "centralized":
            # Centralized training
            from core.centralized_training import train_centralized
            results = train_centralized(
                train_data=train_data,
                val_data=val_data,
                test_source=test_source,
                test_target=test_target,
                use_kd=use_kd,
                seed=seed,
                results_manager=results_manager
            )
        else:
            # Federated training
            trainer = FederatedTrainer(
                algorithm=algo,
                num_clients=10,
                num_rounds=20,
                local_epochs=5,
                lr=0.001,
                use_kd=use_kd,
                kd_alpha=0.3,  # Phase 1 uses fixed parameters
                kd_tau=4,
                seed=seed
            )
            
            results = trainer.train(
                client_partitions=client_partitions,
                val_data=val_data,
                test_source=test_source,
                test_target=test_target,
                results_manager=results_manager
            )
        
        # Extract metrics
        return {
            "source_accuracy": float(results.get("source_accuracy", 0)),
            "source_f1": float(results.get("source_f1", 0)),
            "target_accuracy": float(results.get("target_accuracy", 0)),
            "target_f1": float(results.get("target_f1", 0)),
            "convergence_rounds": int(results.get("convergence_rounds", 20)),
            "final_loss": float(results.get("final_loss", 0)),
            "total_time_s": float(results.get("total_time_s", 0))
        }
    
    def run_all_experiments(self):
        """Run all 7 methods × 3 seeds = 21 experiments"""
        
        # Load data once
        print("Loading datasets...")
        plantvillage = load_plantvillage()
        plantdoc = load_plantdoc()
        
        # Split into train/val/test
        train_data, val_data, test_source = stratified_split(
            plantvillage,
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2
        )
        test_target = plantdoc  # Use full PlantDoc as test
        
        print(f"✓ Loaded PlantVillage: {len(train_data)} train, {len(val_data)} val, {len(test_source)} test")
        print(f"✓ Loaded PlantDoc (target): {len(test_target)}")
        
        experiment_count = 0
        total_experiments = len(self.methods) * len(self.seeds)
        
        for method in self.methods:
            if method not in self.results["methods"]:
                self.results["methods"][method] = {
                    "seed_42": {},
                    "seed_123": {},
                    "seed_456": {},
                    "mean": {},
                    "std": {}
                }
            
            for seed in self.seeds:
                experiment_count += 1
                print(f"\n[{experiment_count}/{total_experiments}] Starting experiment...")
                
                try:
                    metrics = self.run_method(
                        method=method,
                        seed=seed,
                        train_data=train_data,
                        val_data=val_data,
                        test_source=test_source,
                        test_target=test_target
                    )
                    
                    seed_key = f"seed_{seed}"
                    self.results["methods"][method][seed_key] = metrics
                    
                    print(f"✓ Complete: {method} seed={seed}")
                    print(f"  - Source Acc: {metrics['source_accuracy']:.2f}%")
                    print(f"  - Target Acc: {metrics['target_accuracy']:.2f}%")
                    print(f"  - Target F1:  {metrics['target_f1']:.2f}%")
                    
                except Exception as e:
                    print(f"✗ FAILED: {method} seed={seed}")
                    print(f"  Error: {str(e)}")
                    self.results["methods"][method][seed_key] = {
                        "error": str(e)
                    }
        
        # Compute statistics
        self.compute_statistics()
        self.save_results()
    
    def compute_statistics(self):
        """Compute mean ± std for all methods"""
        print("\n" + "="*70)
        print("COMPUTING STATISTICS")
        print("="*70)
        
        for method, data in self.results["methods"].items():
            seed_results = [
                data.get(f"seed_{s}", {}) for s in self.seeds
            ]
            
            # Filter out failed runs
            valid_results = [r for r in seed_results if "error" not in r]
            
            if len(valid_results) < 3:
                print(f"⚠️  {method}: Only {len(valid_results)}/3 seeds succeeded")
                continue
            
            # Extract metrics
            src_accs = [r["source_accuracy"] for r in valid_results]
            src_f1s = [r["source_f1"] for r in valid_results]
            tgt_accs = [r["target_accuracy"] for r in valid_results]
            tgt_f1s = [r["target_f1"] for r in valid_results]
            
            # Compute mean and std
            self.results["methods"][method]["mean"] = {
                "source_accuracy": f"{np.mean(src_accs):.2f}",
                "source_f1": f"{np.mean(src_f1s):.2f}",
                "target_accuracy": f"{np.mean(tgt_accs):.2f}",
                "target_f1": f"{np.mean(tgt_f1s):.2f}"
            }
            
            self.results["methods"][method]["std"] = {
                "source_accuracy": f"{np.std(src_accs):.2f}",
                "source_f1": f"{np.std(src_f1s):.2f}",
                "target_accuracy": f"{np.std(tgt_accs):.2f}",
                "target_f1": f"{np.std(tgt_f1s):.2f}"
            }
            
            print(f"✓ {method}:")
            print(f"  Source Acc: {self.results['methods'][method]['mean']['source_accuracy']} ± {self.results['methods'][method]['std']['source_accuracy']}%")
            print(f"  Target Acc: {self.results['methods'][method]['mean']['target_accuracy']} ± {self.results['methods'][method]['std']['target_accuracy']}%")
            print(f"  Target F1:  {self.results['methods'][method]['mean']['target_f1']} ± {self.results['methods'][method]['std']['target_f1']}%")
    
    def save_results(self):
        """Save results to JSON"""
        output_file = self.output_dir / "reproducibility_results_phase1.json"
        
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✅ Results saved to: {output_file}")
        
        # Also print summary table
        print("\n" + "="*80)
        print("PHASE 1 SUMMARY TABLE")
        print("="*80)
        print(f"{'Method':<25} {'Src Acc (%)':<15} {'Tgt Acc (%)':<15} {'Tgt F1 (%)':<15}")
        print("-"*80)
        
        for method in self.methods:
            data = self.results["methods"][method]
            if "mean" in data:
                print(f"{method:<25} {data['mean']['source_accuracy']:<6}±{data['std']['source_accuracy']:<6} "
                      f"{data['mean']['target_accuracy']:<6}±{data['std']['target_accuracy']:<6} "
                      f"{data['mean']['target_f1']:<6}±{data['std']['target_f1']:<6}")


if __name__ == "__main__":
    print("""
    ╔═════════════════════════════════════════════════════════════════╗
    ║  PHASE 1: MULTI-SEED REPRODUCIBILITY EXPERIMENTS               ║
    ║  7 Methods × 3 Seeds = 21 Total Configurations                 ║
    ║  Expected Time: 3-4 hours on Kaggle T4 GPU                     ║
    ╚═════════════════════════════════════════════════════════════════╝
    """)
    
    runner = Phase1ReproducibilityRunner()
    runner.run_all_experiments()
    
    print("\n" + "="*80)
    print("✅ PHASE 1 COMPLETE!")
    print("="*80)
    print("Next steps:")
    print("  1. Download reproducibility_results_phase1.json from Kaggle")
    print("  2. Integrate results into paper Table I")
    print("  3. Proceed to Phase 2 (KD ablation)")
