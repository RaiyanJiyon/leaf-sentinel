"""
Phase 1: Multi-Seed Reproducibility Runner (CORRECTED)
Runs all 7 methods with 3 random seeds and collects statistics.
"""

import json
import os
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
from utils.reproducibility import set_seeds, get_environment_metadata
from utils.results_manager import create_results_dir, save_json
from data.data_utils import make_dataloader
from data.augmentation import AugmentationPipeline
from data.data_splitter import StratifiedSplitter
from data.dataset_loaders import PlantVillageDataset, PlantDocDataset
from models.model_factory import get_teacher_and_student
from distillation.distillation_loss import KnowledgeDistillationLoss
from evaluation.metrics import compute_metrics_per_class

logger = get_logger(__name__)


class Phase1ReproducibilityRunner:
    """Runs all methods with multiple seeds for reproducibility statistics"""
    
    def __init__(self, config_path="config/config.yaml", seeds=[42, 123, 456]):
        self.config_path = config_path
        self.seeds = seeds
        self.cfg = load_config(config_path)
        
        # Setup results directory
        results_root = Path(self.cfg["results"]["root"]) / "phase1_reproducibility"
        results_root.mkdir(parents=True, exist_ok=True)
        setup_root_logger(results_root)
        
        self.results_root = results_root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "seeds": seeds,
            "methods": {}
        }
    
    def run_federated_experiment(self, exp_config, seed):
        """Run a single federated experiment"""
        set_seeds(seed)
        
        print(f"\n{'='*70}")
        print(f"  Running: {exp_config.name}")
        print(f"  Seed: {seed}")
        print(f"{'='*70}")
        
        # Create experiment with this seed
        exp = ExperimentConfig(
            name=exp_config.name,
            algorithm=exp_config.algorithm,
            iid_mode=exp_config.iid_mode,
            use_kd=exp_config.use_kd,
            seed=seed
        )
        
        runner = ExperimentRunner(
            config=self.cfg,
            experiment=exp,
            results_root=self.results_root
        )
        
        # Run and return results
        try:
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
            return {
                "source_accuracy": 0.0,
                "source_f1": 0.0,
                "target_accuracy": 0.0,
                "target_f1": 0.0,
                "final_loss": 9999.0,
                "convergence_rounds": 0,
                "error": str(e)
            }
    
    def run_centralized_baseline(self, seed):
        """Run centralized training baseline directly"""
        set_seeds(seed)
        
        print(f"\n{'='*70}")
        print(f"  Running: Centralized Training")
        print(f"  Seed: {seed}")
        print(f"{'='*70}")
        
        try:
            # Load config and data
            data_root = get_data_root(self.cfg)
            device = self.device
            
            # Create datasets
            aug_train = AugmentationPipeline(mode="train")
            aug_val = AugmentationPipeline(mode="val")
            
            train_ds = PlantVillageDataset(
                root=data_root,
                split="train",
                augmentation=aug_train
            )
            val_ds = PlantVillageDataset(
                root=data_root,
                split="val",
                augmentation=aug_val
            )
            test_target_ds = PlantDocDataset(
                root=data_root,
                augmentation=aug_val
            )
            
            # Create dataloaders
            train_loader = DataLoader(
                train_ds,
                batch_size=self.cfg["training"].get("batch_size", 32),
                shuffle=True,
                num_workers=4
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=self.cfg["training"].get("batch_size", 32),
                shuffle=False,
                num_workers=4
            )
            test_loader = DataLoader(
                test_target_ds,
                batch_size=self.cfg["training"].get("batch_size", 32),
                shuffle=False,
                num_workers=4
            )
            
            # Get models
            teacher, student = get_teacher_and_student(self.cfg)
            teacher = teacher.to(device)
            student = student.to(device)
            
            # Train student model on centralized data
            optimizer = torch.optim.Adam(
                student.parameters(),
                lr=self.cfg["training"].get("learning_rate", 0.001)
            )
            criterion = nn.CrossEntropyLoss()
            epochs = self.cfg["training"].get("epochs_student", 50)
            
            best_val_acc = 0
            for epoch in range(epochs):
                # Training
                student.train()
                total_loss = 0
                for batch_idx, (images, labels) in enumerate(train_loader):
                    images, labels = images.to(device), labels.to(device)
                    
                    optimizer.zero_grad()
                    outputs = student(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                
                # Validation
                student.eval()
                val_acc = 0
                with torch.no_grad():
                    for images, labels in val_loader:
                        images, labels = images.to(device), labels.to(device)
                        outputs = student(images)
                        pred = outputs.argmax(dim=1)
                        val_acc += (pred == labels).sum().item()
                
                val_acc = val_acc / len(val_ds)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                
                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Val_Acc={val_acc:.4f}")
            
            # Evaluate on source and target
            source_acc, source_f1 = self._evaluate(student, val_loader, device, "val")
            target_acc, target_f1 = self._evaluate(student, test_loader, device, "test")
            
            return {
                "source_accuracy": float(source_acc),
                "source_f1": float(source_f1),
                "target_accuracy": float(target_acc),
                "target_f1": float(target_f1),
                "final_loss": float(total_loss / len(train_loader)),
                "convergence_rounds": epochs
            }
        
        except Exception as e:
            logger.error(f"Centralized training failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                "source_accuracy": 0.0,
                "source_f1": 0.0,
                "target_accuracy": 0.0,
                "target_f1": 0.0,
                "final_loss": 9999.0,
                "convergence_rounds": 0,
                "error": str(e)
            }
    
    def _evaluate(self, model, loader, device, split_name):
        """Evaluate model on a dataset"""
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        acc = (all_preds == all_labels).mean()
        
        # Compute F1 (macro)
        from sklearn.metrics import f1_score
        try:
            f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        except:
            f1 = 0.0
        
        return acc * 100, f1 * 100
    
    def run_all_experiments(self):
        """Run all methods with all seeds"""
        
        # Add centralized as first method
        all_methods = ["centralized"] + [e.name for e in EXPERIMENT_SUITE]
        
        for method_idx, method_name in enumerate(all_methods, 1):
            print(f"\n\n{'#'*70}")
            print(f"# Method {method_idx}/{len(all_methods)}: {method_name}")
            print(f"{'#'*70}")
            
            self.results["methods"][method_name] = {
                "seed_results": {}
            }
            
            for seed_idx, seed in enumerate(self.seeds, 1):
                print(f"\n[Seed {seed_idx}/3] Running with seed={seed}...")
                
                try:
                    if method_name == "centralized":
                        run_results = self.run_centralized_baseline(seed)
                    else:
                        exp_config = next(e for e in EXPERIMENT_SUITE if e.name == method_name)
                        run_results = self.run_federated_experiment(exp_config, seed)
                    
                    seed_key = f"seed_{seed}"
                    self.results["methods"][method_name]["seed_results"][seed_key] = run_results
                    
                    if "error" not in run_results:
                        print(f"✅ Complete - Tgt Acc: {run_results['target_accuracy']:.2f}%")
                    else:
                        print(f"⚠️ Error: {run_results['error']}")
                    
                except Exception as e:
                    logger.error(f"Failed for {method_name} seed={seed}: {e}")
                    import traceback
                    traceback.print_exc()
                    self.results["methods"][method_name]["seed_results"][f"seed_{seed}"] = {
                        "error": str(e)
                    }
    
    def compute_statistics(self):
        """Compute mean and std for all methods"""
        
        for method, method_data in self.results["methods"].items():
            seed_results = method_data["seed_results"]
            
            # Extract all metrics
            src_accs = []
            src_f1s = []
            tgt_accs = []
            tgt_f1s = []
            
            for seed_key, run_result in seed_results.items():
                if "error" not in run_result:
                    src_accs.append(run_result["source_accuracy"])
                    src_f1s.append(run_result["source_f1"])
                    tgt_accs.append(run_result["target_accuracy"])
                    tgt_f1s.append(run_result["target_f1"])
            
            if src_accs:
                method_data["statistics"] = {
                    "source_accuracy": {
                        "mean": float(np.mean(src_accs)),
                        "std": float(np.std(src_accs)),
                        "min": float(np.min(src_accs)),
                        "max": float(np.max(src_accs))
                    },
                    "source_f1": {
                        "mean": float(np.mean(src_f1s)),
                        "std": float(np.std(src_f1s)),
                        "min": float(np.min(src_f1s)),
                        "max": float(np.max(src_f1s))
                    },
                    "target_accuracy": {
                        "mean": float(np.mean(tgt_accs)),
                        "std": float(np.std(tgt_accs)),
                        "min": float(np.min(tgt_accs)),
                        "max": float(np.max(tgt_accs))
                    },
                    "target_f1": {
                        "mean": float(np.mean(tgt_f1s)),
                        "std": float(np.std(tgt_f1s)),
                        "min": float(np.min(tgt_f1s)),
                        "max": float(np.max(tgt_f1s))
                    }
                }
    
    def save_results(self):
        """Save results to JSON"""
        self.compute_statistics()
        
        output_file = self.results_root / "phase1_results.json"
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✅ Results saved to {output_file}")
        
        # Print summary
        print(f"\n{'='*70}")
        print("PHASE 1 SUMMARY")
        print(f"{'='*70}")
        
        for method, method_data in self.results["methods"].items():
            if "statistics" in method_data:
                stats = method_data["statistics"]
                src_acc_mean = stats['source_accuracy']['mean']
                src_acc_std = stats['source_accuracy']['std']
                tgt_acc_mean = stats['target_accuracy']['mean']
                tgt_acc_std = stats['target_accuracy']['std']
                
                print(f"\n{method}:")
                print(f"  Source Acc: {src_acc_mean:.2f} ± {src_acc_std:.2f}")
                print(f"  Target Acc: {tgt_acc_mean:.2f} ± {tgt_acc_std:.2f}")


if __name__ == "__main__":
    runner = Phase1ReproducibilityRunner(
        config_path="config/config.yaml",
        seeds=[42, 123, 456]
    )
    
    print("\n" + "="*70)
    print("PHASE 1: MULTI-SEED REPRODUCIBILITY")
    print("="*70)
    print(f"Methods: 7 (Centralized + 6 Federated)")
    print(f"Seeds: {runner.seeds}")
    print(f"Total runs: {7 * len(runner.seeds)} = 21 runs")
    print("="*70)
    
    runner.run_all_experiments()
    runner.save_results()
    
    print("\n✅ PHASE 1 COMPLETE!")
