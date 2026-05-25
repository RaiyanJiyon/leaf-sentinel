#!/usr/bin/env python3
"""
Phase 4: Scaling Experiments (Optional)
========================================
Tests federated learning performance as number of clients scales
from 10 → 25 → 50 → 100 to demonstrate IoT edge deployment viability.

Scaling Configurations:
  - Baseline: 10 clients, 20 rounds (already tested in Phase 1)
  - Exp 1: 25 clients, 15 rounds (communication efficient)
  - Exp 2: 50 clients, 10 rounds (further reduced rounds)
  - Exp 3: 100 clients, 10 rounds (full scale edge deployment)

Usage (on Kaggle):
    %cd /kaggle/working/fed-edge-crop
    !python scripts/phase4_scaling.py

Notes:
  - All configs use non-IID data distribution (realistic farm heterogeneity)
  - Best KD parameters from Phase 2 are used
  - Demonstrates convergence speed vs communication cost trade-off
  - Expected time: 2-3 hours on Kaggle T4 GPU (can parallelize if needed)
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

from core.federated_training import FederatedTrainer
from data.data_splitter import stratified_split, create_non_iid_partitions
from data.dataset_loaders import load_plantvillage, load_plantdoc
from utils.results_manager import ResultsManager


class Phase4ScalingRunner:
    """Runs Phase 4 scaling experiments"""
    
    def __init__(self, output_dir="results/phase4_scaling", best_kd_params=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Scaling configurations
        self.configs = [
            {"scale_id": "baseline", "num_clients": 10, "num_rounds": 20, "name": "10_clients_20rounds"},
            {"scale_id": 1, "num_clients": 25, "num_rounds": 15, "name": "25_clients_15rounds"},
            {"scale_id": 2, "num_clients": 50, "num_rounds": 10, "name": "50_clients_10rounds"},
            {"scale_id": 3, "num_clients": 100, "num_rounds": 10, "name": "100_clients_10rounds"},
        ]
        
        # Best KD parameters from Phase 2 (defaults if not provided)
        self.kd_alpha = best_kd_params.get("alpha", 0.3) if best_kd_params else 0.3
        self.kd_tau = best_kd_params.get("tau", 4) if best_kd_params else 4
        
        self.seed = 42
        self.local_epochs = 5
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "seed": self.seed,
            "kd_alpha": self.kd_alpha,
            "kd_tau": self.kd_tau,
            "scaling_experiments": {}
        }
    
    def set_seed(self, seed):
        """Set all random seeds for reproducibility"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    def run_scale(self, config, train_data, val_data, test_source, test_target):
        """Run single scaling experiment"""
        scale_id = config["scale_id"]
        num_clients = config["num_clients"]
        num_rounds = config["num_rounds"]
        
        print(f"\n{'='*80}")
        print(f"Scale Experiment: {num_clients} clients, {num_rounds} rounds")
        print(f"{'='*80}")
        
        self.set_seed(self.seed)
        
        # Initialize results tracking
        results_manager = ResultsManager(
            exp_name=f"scale_{scale_id}",
            root_dir=self.output_dir
        )
        
        # Create non-IID partitions with appropriate number of clients
        client_partitions = create_non_iid_partitions(
            train_data=train_data,
            num_clients=num_clients,
            dirichlet_alpha=0.5,
            seed=self.seed
        )
        
        # Adjust learning rate based on client count (gradient accumulation)
        # lr_scaled = base_lr / sqrt(num_clients)
        base_lr = 0.001
        lr_scaled = base_lr / (np.sqrt(num_clients / 10))
        
        # Run federated training
        trainer = FederatedTrainer(
            algorithm="fedavg",
            num_clients=num_clients,
            num_rounds=num_rounds,
            local_epochs=self.local_epochs,
            lr=lr_scaled,
            use_kd=True,
            kd_alpha=self.kd_alpha,
            kd_tau=self.kd_tau,
            seed=self.seed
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
            "scale_id": scale_id,
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "source_accuracy": float(results.get("source_accuracy", 0)),
            "source_f1": float(results.get("source_f1", 0)),
            "target_accuracy": float(results.get("target_accuracy", 0)),
            "target_f1": float(results.get("target_f1", 0)),
            "convergence_rounds": int(results.get("convergence_rounds", num_rounds)),
            "total_time_s": float(results.get("total_time_s", 0)),
            "communication_cost_mb": float(num_clients * num_rounds * 12.43),  # Rough estimate: ~12.43 MB per round per client
            "rounds_to_convergence": int(results.get("convergence_rounds", num_rounds))
        }
    
    def run_all_scales(self):
        """Run all scaling experiments"""
        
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
        test_target = plantdoc
        
        print(f"✓ Loaded PlantVillage: {len(train_data)} train, {len(val_data)} val, {len(test_source)} test")
        print(f"✓ Loaded PlantDoc (target): {len(test_target)}")
        
        for config in self.configs:
            scale_id = config["scale_id"]
            
            try:
                metrics = self.run_scale(
                    config=config,
                    train_data=train_data,
                    val_data=val_data,
                    test_source=test_source,
                    test_target=test_target
                )
                
                config_key = f"scale_{scale_id}"
                self.results["scaling_experiments"][config_key] = metrics
                
                print(f"✓ Scale {scale_id} Complete")
                print(f"  - Clients: {config['num_clients']}, Rounds: {config['num_rounds']}")
                print(f"  - Source Acc: {metrics['source_accuracy']:.2f}%")
                print(f"  - Target Acc: {metrics['target_accuracy']:.2f}%")
                print(f"  - Target F1:  {metrics['target_f1']:.2f}%")
                print(f"  - Convergence: {metrics['rounds_to_convergence']} rounds")
                print(f"  - Comm Cost: {metrics['communication_cost_mb']:.1f} MB")
                print(f"  - Time: {metrics['total_time_s']:.1f}s ({metrics['total_time_s']/60:.1f} min)")
                
            except Exception as e:
                print(f"✗ Scale {scale_id} FAILED")
                print(f"  Error: {str(e)}")
                self.results["scaling_experiments"][f"scale_{scale_id}"] = {
                    "error": str(e)
                }
        
        self.analyze_scaling()
        self.save_results()
    
    def analyze_scaling(self):
        """Analyze scaling trends"""
        print("\n" + "="*80)
        print("SCALING ANALYSIS")
        print("="*80)
        
        valid_scales = {
            k: v for k, v in self.results["scaling_experiments"].items()
            if "error" not in v
        }
        
        if len(valid_scales) < 2:
            print("⚠️  Insufficient data for scaling analysis")
            return
        
        # Extract scaling metrics
        scales = sorted(valid_scales.items(), key=lambda x: x[1].get("num_clients", 0))
        
        print("\nScaling Performance Trends:")
        print(f"{'Clients':<10} {'Target Acc':<15} {'Conv Rounds':<15} {'Comm Cost (MB)':<20}")
        print("-"*60)
        
        for scale_name, metrics in scales:
            print(f"{metrics['num_clients']:<10} {metrics['target_accuracy']:<6.2f}%  "
                  f"{metrics['rounds_to_convergence']:<6}  "
                  f"{metrics['communication_cost_mb']:<8.1f}")
        
        # Calculate efficiency metrics
        baseline = [v for k, v in scales if k == "scale_baseline"]
        if baseline:
            baseline_metrics = baseline[0][1]
            print("\nRelative to Baseline (10 clients):")
            for scale_name, metrics in scales[1:]:
                acc_diff = metrics["target_accuracy"] - baseline_metrics["target_accuracy"]
                comm_ratio = metrics["communication_cost_mb"] / baseline_metrics["communication_cost_mb"]
                print(f"  {metrics['num_clients']:>3} clients: Acc {acc_diff:+.2f}pp, Comm ×{comm_ratio:.2f}")
    
    def save_results(self):
        """Save results to JSON"""
        output_file = self.output_dir / "scaling_results_phase4.json"
        
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✅ Results saved to: {output_file}")


if __name__ == "__main__":
    print("""
    ╔═════════════════════════════════════════════════════════════════╗
    ║  PHASE 4: SCALING EXPERIMENTS (OPTIONAL)                       ║
    ║  Demonstrates federated learning viability for large-scale IoT  ║
    ║  Tests: 10 → 25 → 50 → 100 clients                            ║
    ║  Expected Time: 2-3 hours on Kaggle T4 GPU                     ║
    ╚═════════════════════════════════════════════════════════════════╝
    """)
    
    # Load best KD params from Phase 2 (if available)
    phase2_results = Path("results/phase2_kd_ablation/kd_ablation_results_phase2.json")
    best_kd = None
    if phase2_results.exists():
        with open(phase2_results) as f:
            phase2_data = json.load(f)
            if "best_config" in phase2_data:
                best_kd = {
                    "alpha": phase2_data["best_config"]["alpha"],
                    "tau": phase2_data["best_config"]["tau"]
                }
    
    runner = Phase4ScalingRunner(best_kd_params=best_kd)
    runner.run_all_scales()
    
    print("\n" + "="*80)
    print("✅ PHASE 4 COMPLETE!")
    print("="*80)
    print("Next steps:")
    print("  1. Download scaling_results_phase4.json from Kaggle")
    print("  2. Add scaling analysis to paper Appendix")
    print("  3. Proceed to Phase 5 (paper finalization)")
