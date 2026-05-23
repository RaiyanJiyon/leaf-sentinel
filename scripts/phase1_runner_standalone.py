"""
Phase 1: Multi-Seed Reproducibility Runner (STANDALONE - NO SUBPROCESS)
Completely self-contained - runs all experiments in-process without calling external scripts.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import load_config, get_data_root
from experiments.experiment_manager import ExperimentRunner
from experiments.experiment_config import EXPERIMENT_SUITE, ExperimentConfig
from utils.logging_utils import setup_root_logger, get_logger
from utils.reproducibility import set_seeds
from data.augmentation import AugmentationPipeline
from data.dataset_loaders import PlantVillageDataset, PlantDocDataset
from models.model_factory import get_teacher_and_student

logger = get_logger(__name__)


class Phase1Runner:
    """Run all methods with multiple seeds for reproducibility"""
    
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
    
    def train_centralized(self, seed):
        """Standalone centralized training - no external function calls"""
        set_seeds(seed)
        
        try:
            data_root = get_data_root(self.cfg)
            device = self.device
            
            print(f"    Loading datasets...")
            aug_train = AugmentationPipeline(mode="train")
            aug_val = AugmentationPipeline(mode="val")
            
            train_ds = PlantVillageDataset(root=data_root, split="train", augmentation=aug_train)
            val_ds = PlantVillageDataset(root=data_root, split="val", augmentation=aug_val)
            test_ds = PlantDocDataset(root=data_root, augmentation=aug_val)
            
            batch_size = self.cfg["training"].get("batch_size", 32)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
            
            print(f"    Loading student model...")
            _, student = get_teacher_and_student(self.cfg)
            student = student.to(device)
            
            # Training loop
            optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            epochs = 30
            
            print(f"    Training for {epochs} epochs...")
            for epoch in range(epochs):
                student.train()
                total_loss = 0
                num_batches = 0
                
                for images, labels in train_loader:
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = student(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    num_batches += 1
                
                if (epoch + 1) % 10 == 0:
                    print(f"      Epoch {epoch+1}/{epochs}: Loss={total_loss/num_batches:.4f}")
            
            # Evaluate
            src_acc, src_f1 = self._eval(student, val_loader, device)
            tgt_acc, tgt_f1 = self._eval(student, test_loader, device)
            
            print(f"    ✓ Source Acc: {src_acc:.2f}%, Target Acc: {tgt_acc:.2f}%")
            
            return {
                "source_accuracy": float(src_acc),
                "source_f1": float(src_f1),
                "target_accuracy": float(tgt_acc),
                "target_f1": float(tgt_f1),
                "final_loss": float(total_loss / num_batches),
                "convergence_rounds": epochs
            }
        
        except Exception as e:
            logger.error(f"Centralized training failed: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}
    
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
            
            runner = ExperimentRunner(config=self.cfg, experiment=exp, results_root=self.results_root)
            results = runner.run()
            
            return {
                "source_accuracy": float(results.get("source_accuracy", 0)),
                "source_f1": float(results.get("source_f1", 0)),
                "target_accuracy": float(results.get("target_accuracy", 0)),
                "target_f1": float(results.get("target_f1", 0)),
                "final_loss": float(results.get("final_loss", 0)),
                "convergence_rounds": int(results.get("convergence_rounds", 0))
            }
        
        except Exception as e:
            logger.error(f"Federated training failed: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}
    
    def _eval(self, model, loader, device):
        """Evaluate model"""
        model.eval()
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        acc = (all_preds == all_labels).mean() * 100
        
        try:
            from sklearn.metrics import f1_score
            f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) * 100
        except:
            f1 = 0.0
        
        return acc, f1
    
    def run_all(self):
        """Run all methods with all seeds"""
        
        all_methods = ["centralized"] + [e.name for e in EXPERIMENT_SUITE]
        
        for method_idx, method_name in enumerate(all_methods, 1):
            print(f"\n{'#'*70}")
            print(f"# Method {method_idx}/{len(all_methods)}: {method_name}")
            print(f"{'#'*70}")
            
            self.results["methods"][method_name] = {"seed_results": {}}
            
            for seed_idx, seed in enumerate(self.seeds, 1):
                print(f"\n  [Seed {seed_idx}/{len(self.seeds)}] seed={seed}...")
                
                try:
                    if method_name == "centralized":
                        run_result = self.train_centralized(seed)
                    else:
                        exp_config = next(e for e in EXPERIMENT_SUITE if e.name == method_name)
                        run_result = self.train_federated(exp_config, seed)
                    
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
            
            src_accs = [r["source_accuracy"] for r in seed_results.values() if "error" not in r]
            src_f1s = [r["source_f1"] for r in seed_results.values() if "error" not in r]
            tgt_accs = [r["target_accuracy"] for r in seed_results.values() if "error" not in r]
            tgt_f1s = [r["target_f1"] for r in seed_results.values() if "error" not in r]
            
            if src_accs:
                method_data["statistics"] = {
                    "source_accuracy": {"mean": float(np.mean(src_accs)), "std": float(np.std(src_accs))},
                    "source_f1": {"mean": float(np.mean(src_f1s)), "std": float(np.std(src_f1s))},
                    "target_accuracy": {"mean": float(np.mean(tgt_accs)), "std": float(np.std(tgt_accs))},
                    "target_f1": {"mean": float(np.mean(tgt_f1s)), "std": float(np.std(tgt_f1s))}
                }
    
    def save_results(self):
        """Save and display results"""
        self.compute_stats()
        
        output_file = self.results_root / "phase1_results.json"
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✅ Results saved to: {output_file}\n")
        
        # Summary table
        print("="*80)
        print("PHASE 1 SUMMARY - REPRODUCIBILITY RESULTS (Mean ± Std)")
        print("="*80)
        print(f"{'Method':<30} {'Source Acc':<20} {'Target Acc':<20}")
        print("-"*80)
        
        for method, method_data in self.results["methods"].items():
            if "statistics" in method_data:
                stats = method_data["statistics"]
                src = stats['source_accuracy']
                tgt = stats['target_accuracy']
                print(f"{method:<30} {src['mean']:.2f}±{src['std']:.2f}%          {tgt['mean']:.2f}±{tgt['std']:.2f}%")
        
        print("="*80)


if __name__ == "__main__":
    print("\n" + "="*80)
    print("PHASE 1: MULTI-SEED REPRODUCIBILITY (STANDALONE VERSION)")
    print("="*80)
    print("Methods: 7 (Centralized + 6 Federated)")
    print("Seeds: [42, 123, 456]")
    print("Total Runs: 21")
    print("="*80 + "\n")
    
    runner = Phase1Runner(config_path="config/config.yaml", seeds=[42, 123, 456])
    runner.run_all()
    runner.save_results()
    
    print("\n" + "="*80)
    print("✅ PHASE 1 COMPLETE - ALL EXPERIMENTS FINISHED")
    print("="*80 + "\n")
