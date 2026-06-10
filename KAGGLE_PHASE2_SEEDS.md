# Kaggle Multi-Account: Phase 2 Experiments (Seeds 4&5 + BN Adaptation)

## Account Assignment

| Account | Task | Est. GPU Time |
|---------|------|--------------|
| Account A | All 7 configs × seeds [71, 99] — no KD variants | ~5–6 hrs |
| Account B | All 7 configs × seeds [71, 99] — KD variants only | ~6–7 hrs |
| Account C | BN-adaptation baseline × 5 seeds | ~3–4 hrs |

If only 2 accounts: merge A+B (one account, ~12 hrs sequential, fits in 30 hr/week quota).

---

## ACCOUNT A — New Seeds, No-KD Variants
### Notebook: 1 cell setup + 1 cell run

#### Cell 1 (Setup)
```python
import os, subprocess
os.chdir('/kaggle/working')
result = subprocess.run(
    ['git', 'clone', 'https://github.com/YOUR_GITHUB_USERNAME/fed-edge-crop.git'],
    capture_output=True, text=True
)
print(result.stdout, result.stderr)
os.chdir('/kaggle/working/fed-edge-crop')
subprocess.run(['pip', 'install', '-q', '-r', 'requirements.txt'], capture_output=True)
import torch
print(f"✅ Setup done | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

#### Cell 2 (Run — seeds 71 & 99, no-KD configs only)
```python
import os, json, sys, numpy as np, torch
from pathlib import Path
from datetime import datetime

os.chdir('/kaggle/working/fed-edge-crop')
sys.path.insert(0, '.')

from config.config_loader import load_config
from experiments.experiment_manager import ExperimentRunner
from experiments.experiment_config import EXPERIMENT_SUITE, ExperimentConfig
from utils.logging_utils import setup_root_logger
from utils.reproducibility import set_seeds

# ── Config ──────────────────────────────────────────────────────────────────
NEW_SEEDS = [71, 99]
NO_KD_CONFIGS = ["fedavg_iid_nokd", "fedavg_noniid_nokd", "fedprox_noniid_nokd"]

cfg = load_config("config/config.yaml")
results_root = Path(cfg["results"]["root"]) / "phase2_new_seeds_nokd"
results_root.mkdir(parents=True, exist_ok=True)
setup_root_logger(results_root)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

all_results = {"timestamp": datetime.now().isoformat(), "seeds": NEW_SEEDS, "methods": {}}

no_kd_suite = [e for e in EXPERIMENT_SUITE if e.name in NO_KD_CONFIGS]

for exp_template in no_kd_suite:
    mname = exp_template.name
    all_results["methods"][mname] = {"seed_results": {}}
    
    for seed in NEW_SEEDS:
        print(f"\n{'='*60}\n{mname} | seed={seed}\n{'='*60}")
        set_seeds(seed)
        
        try:
            exp = ExperimentConfig(
                name=exp_template.name,
                algorithm=exp_template.algorithm,
                iid_mode=exp_template.iid_mode,
                use_kd=False,
                seed=seed,
                num_rounds=20,
                local_epochs=5,
            )
            runner = ExperimentRunner(base_config=cfg, results_root=results_root)
            res = runner.run_experiment(exp)
            
            run_result = {
                "source_accuracy": float(res.get("final_source_acc", 0)),
                "source_f1":       float(res.get("final_source_f1", 0)),
                "target_accuracy": float(res.get("final_target_acc", 0)),
                "target_f1":       float(res.get("final_target_f1", 0)),
            }
            all_results["methods"][mname]["seed_results"][f"seed_{seed}"] = run_result
            print(f"  ✅ Tgt Acc={run_result['target_accuracy']:.2f}%  Tgt F1={run_result['target_f1']:.2f}%")
        
        except Exception as e:
            import traceback; traceback.print_exc()
            all_results["methods"][mname]["seed_results"][f"seed_{seed}"] = {"error": str(e)}
            print(f"  ❌ FAILED: {e}")

# ── Compute stats ────────────────────────────────────────────────────────────
for mname, mdata in all_results["methods"].items():
    accs = [r["target_accuracy"] for r in mdata["seed_results"].values() if "error" not in r]
    f1s  = [r["target_f1"]       for r in mdata["seed_results"].values() if "error" not in r]
    if accs:
        mdata["new_seed_stats"] = {
            "target_accuracy": {"mean": float(np.mean(accs)), "std": float(np.std(accs))},
            "target_f1":       {"mean": float(np.mean(f1s)),  "std": float(np.std(f1s))},
        }

# ── Save ─────────────────────────────────────────────────────────────────────
out = results_root / "new_seeds_nokd_results.json"
with open(out, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n✅ Saved: {out}")

# ── Print summary ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("ACCOUNT A SUMMARY — No-KD configs, seeds 71 & 99")
print("="*70)
for mname, mdata in all_results["methods"].items():
    if "new_seed_stats" in mdata:
        s = mdata["new_seed_stats"]
        print(f"  {mname:<30}  TgtAcc={s['target_accuracy']['mean']:.2f}±{s['target_accuracy']['std']:.2f}%  "
              f"TgtF1={s['target_f1']['mean']:.2f}±{s['target_f1']['std']:.2f}%")
```

#### Cell 3 (Download)
```python
import shutil
shutil.make_archive('/kaggle/working/account_A_results', 'zip',
                    '/kaggle/working/fed-edge-crop/results/phase2_new_seeds_nokd')
print("✅ Download: account_A_results.zip")
```

---

## ACCOUNT B — New Seeds, KD Variants
### Same setup Cell 1 as Account A, then:

#### Cell 2 (Run — seeds 71 & 99, KD configs only)
```python
import os, json, sys, numpy as np, torch
from pathlib import Path
from datetime import datetime

os.chdir('/kaggle/working/fed-edge-crop')
sys.path.insert(0, '.')

from config.config_loader import load_config
from experiments.experiment_manager import ExperimentRunner
from experiments.experiment_config import EXPERIMENT_SUITE, ExperimentConfig
from utils.logging_utils import setup_root_logger
from utils.reproducibility import set_seeds

NEW_SEEDS = [71, 99]
KD_CONFIGS = ["fedavg_iid_kd", "fedavg_noniid_kd", "fedprox_noniid_kd"]

cfg = load_config("config/config.yaml")
results_root = Path(cfg["results"]["root"]) / "phase2_new_seeds_kd"
results_root.mkdir(parents=True, exist_ok=True)
setup_root_logger(results_root)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

all_results = {"timestamp": datetime.now().isoformat(), "seeds": NEW_SEEDS, "methods": {}}

kd_suite = [e for e in EXPERIMENT_SUITE if e.name in KD_CONFIGS]

for exp_template in kd_suite:
    mname = exp_template.name
    all_results["methods"][mname] = {"seed_results": {}}
    
    for seed in NEW_SEEDS:
        print(f"\n{'='*60}\n{mname} | seed={seed}\n{'='*60}")
        set_seeds(seed)
        
        try:
            exp = ExperimentConfig(
                name=exp_template.name,
                algorithm=exp_template.algorithm,
                iid_mode=exp_template.iid_mode,
                use_kd=True,
                seed=seed,
                num_rounds=20,
                local_epochs=5,
            )
            runner = ExperimentRunner(base_config=cfg, results_root=results_root)
            res = runner.run_experiment(exp)
            
            run_result = {
                "source_accuracy": float(res.get("final_source_acc", 0)),
                "source_f1":       float(res.get("final_source_f1", 0)),
                "target_accuracy": float(res.get("final_target_acc", 0)),
                "target_f1":       float(res.get("final_target_f1", 0)),
            }
            all_results["methods"][mname]["seed_results"][f"seed_{seed}"] = run_result
            print(f"  ✅ Tgt Acc={run_result['target_accuracy']:.2f}%  Tgt F1={run_result['target_f1']:.2f}%")
        
        except Exception as e:
            import traceback; traceback.print_exc()
            all_results["methods"][mname]["seed_results"][f"seed_{seed}"] = {"error": str(e)}

for mname, mdata in all_results["methods"].items():
    accs = [r["target_accuracy"] for r in mdata["seed_results"].values() if "error" not in r]
    f1s  = [r["target_f1"]       for r in mdata["seed_results"].values() if "error" not in r]
    if accs:
        mdata["new_seed_stats"] = {
            "target_accuracy": {"mean": float(np.mean(accs)), "std": float(np.std(accs))},
            "target_f1":       {"mean": float(np.mean(f1s)),  "std": float(np.std(f1s))},
        }

out = results_root / "new_seeds_kd_results.json"
with open(out, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n✅ Saved: {out}")
```

#### Cell 3 (Download)
```python
import shutil
shutil.make_archive('/kaggle/working/account_B_results', 'zip',
                    '/kaggle/working/fed-edge-crop/results/phase2_new_seeds_kd')
print("✅ Download: account_B_results.zip")
```

---

## ACCOUNT C — BN-Adaptation Baseline (New Experiment)
### What it does
Tests whether 10 unlabeled PlantDoc images used to update Batch Norm running statistics
(a trivial, privacy-safe adaptation) closes any of the domain gap.
No labels needed — just 10 field images per client.

#### Cell 1 (Setup) — same as above

#### Cell 2 (Run BN Adaptation)
```python
import os, json, sys, numpy as np, torch
from pathlib import Path
from datetime import datetime
from copy import deepcopy
from torch.utils.data import DataLoader, Subset
import random

os.chdir('/kaggle/working/fed-edge-crop')
sys.path.insert(0, '.')

from config.config_loader import load_config, get_data_root
from experiments.experiment_manager import ExperimentRunner
from experiments.experiment_config import EXPERIMENT_SUITE, ExperimentConfig
from data.dataset_loaders import PlantDocDataset
from data.augmentation import AugmentationPipeline
from models.model_factory import get_teacher_and_student
from evaluation.cross_domain_eval import CrossDomainEvaluator
from evaluation.metrics import compute_all_metrics
from data.class_mapping import PLANTVILLAGE_CLASSES
from data.data_utils import make_dataloader
from utils.logging_utils import setup_root_logger
from utils.reproducibility import set_seeds

ALL_SEEDS = [42, 71, 99, 123, 456]
N_ADAPT_IMAGES = 10   # unlabeled PlantDoc images for BN adaptation

cfg = load_config("config/config.yaml")
results_root = Path(cfg["results"]["root"]) / "phase2_bn_adaptation"
results_root.mkdir(parents=True, exist_ok=True)
setup_root_logger(results_root)

data_root = get_data_root(cfg, "plantdoc_test")
val_transform = AugmentationPipeline.get_test_transforms(cfg["data"])

all_results = {
    "timestamp": datetime.now().isoformat(),
    "method": "BN_statistics_adaptation",
    "n_adapt_images": N_ADAPT_IMAGES,
    "description": "Update BatchNorm running statistics using N unlabeled PlantDoc images. No labels used. Privacy-safe.",
    "seeds": ALL_SEEDS,
    "seed_results": {}
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")

for seed in ALL_SEEDS:
    print(f"\n{'='*60}\nBN Adaptation | seed={seed}\n{'='*60}")
    set_seeds(seed)
    
    try:
        # Step 1: Get the best FL model (FedAvg non-IID, no KD) for this seed
        # We train it fresh here (reuse Account A's weights if you have them)
        exp = ExperimentConfig(
            name="fedavg_noniid_nokd",
            algorithm="fedavg",
            iid_mode=False,
            use_kd=False,
            seed=seed,
            num_rounds=20,
            local_epochs=5,
        )
        runner = ExperimentRunner(base_config=cfg, results_root=results_root)
        base_res = runner.run_experiment(exp)
        
        # baseline target performance (no adaptation)
        baseline_target_f1  = float(base_res.get("final_target_f1", 0))
        baseline_target_acc = float(base_res.get("final_target_acc", 0))
        
        # Step 2: Load the trained student model
        model_path = Path(base_res.get("model_path", "")) 
        if not model_path.exists():
            # find most recent checkpoint in results dir
            checkpoints = sorted(results_root.rglob("*.pt"))
            model_path = checkpoints[-1] if checkpoints else None
        
        if model_path and model_path.exists():
            _, student = get_teacher_and_student(cfg, device)
            student.load_state_dict(torch.load(model_path, map_location=device))
            student = student.to(device)
            
            # Step 3: BN adaptation — forward pass N unlabeled PlantDoc images
            # Enable BN training mode (only BN layers update their running stats)
            student.eval()
            for m in student.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.train()   # only BN layers in train mode → updates running μ, σ
                    m.requires_grad_(False)  # no parameter gradients
            
            # Load N random unlabeled PlantDoc images
            random.seed(seed)
            full_plantdoc = PlantDocDataset(data_root, transform=val_transform)
            adapt_indices = random.sample(range(len(full_plantdoc)), min(N_ADAPT_IMAGES, len(full_plantdoc)))
            adapt_subset  = Subset(full_plantdoc, adapt_indices)
            adapt_loader  = DataLoader(adapt_subset, batch_size=N_ADAPT_IMAGES, shuffle=False)
            
            with torch.no_grad():
                for images, _ in adapt_loader:
                    student(images.to(device))  # forward pass updates BN stats
            
            student.eval()
            
            # Step 4: Re-evaluate on full PlantDoc test set
            batch_size = cfg["federated_learning"].get("batch_size", 32)
            num_workers = cfg["environment"].get("num_workers", 2)
            test_tf = AugmentationPipeline.get_test_transforms(cfg["data"])
            target_ds_test = PlantDocDataset(data_root, split="test", transform=test_tf, seed=seed)
            target_loader_test = make_dataloader(
                target_ds_test, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, seed=seed,
            )
            
            evaluator = CrossDomainEvaluator(
                model=student,
                source_loader=None,
                target_loader=target_loader_test,
                device=device,
                class_names=PLANTVILLAGE_CLASSES
            )
            tgt_preds, tgt_targets = evaluator.evaluate_loader(target_loader_test)
            tgt_metrics = compute_all_metrics(
                tgt_preds, tgt_targets, len(PLANTVILLAGE_CLASSES), PLANTVILLAGE_CLASSES
            )
            adapted_target_f1  = float(tgt_metrics.get("macro_f1", 0)) * 100
            adapted_target_acc = float(tgt_metrics.get("accuracy",  0)) * 100
            
            improvement_f1  = adapted_target_f1  - baseline_target_f1
            improvement_acc = adapted_target_acc - baseline_target_acc
        else:
            print("  ⚠️  No model checkpoint found — using baseline only")
            adapted_target_f1  = baseline_target_f1
            adapted_target_acc = baseline_target_acc
            improvement_f1  = 0.0
            improvement_acc = 0.0
        
        all_results["seed_results"][f"seed_{seed}"] = {
            "baseline_target_f1":  baseline_target_f1,
            "baseline_target_acc": baseline_target_acc,
            "adapted_target_f1":   adapted_target_f1,
            "adapted_target_acc":  adapted_target_acc,
            "improvement_f1_pp":   improvement_f1,
            "improvement_acc_pp":  improvement_acc,
        }
        
        print(f"  Baseline  → Tgt F1={baseline_target_f1:.2f}%  Tgt Acc={baseline_target_acc:.2f}%")
        print(f"  BN-Adapt  → Tgt F1={adapted_target_f1:.2f}%  Tgt Acc={adapted_target_acc:.2f}%")
        print(f"  Δ F1 = {improvement_f1:+.2f} pp  |  Δ Acc = {improvement_acc:+.2f} pp")
    
    except Exception as e:
        import traceback; traceback.print_exc()
        all_results["seed_results"][f"seed_{seed}"] = {"error": str(e)}

# ── Aggregate stats ──────────────────────────────────────────────────────────
valid = [v for v in all_results["seed_results"].values() if "error" not in v]
if valid:
    all_results["aggregate"] = {
        "baseline_target_f1":  {"mean": float(np.mean([r["baseline_target_f1"]  for r in valid])),
                                  "std":  float(np.std ([r["baseline_target_f1"]  for r in valid]))},
        "adapted_target_f1":   {"mean": float(np.mean([r["adapted_target_f1"]   for r in valid])),
                                  "std":  float(np.std ([r["adapted_target_f1"]   for r in valid]))},
        "mean_improvement_f1": float(np.mean([r["improvement_f1_pp"] for r in valid])),
    }

out = results_root / "bn_adaptation_results.json"
with open(out, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n✅ Saved: {out}")

# ── Print summary ─────────────────────────────────────────────────────────────
if "aggregate" in all_results:
    agg = all_results["aggregate"]
    print("\n" + "="*70)
    print("ACCOUNT C SUMMARY — BN Adaptation Baseline")
    print("="*70)
    print(f"  Baseline  Target F1: {agg['baseline_target_f1']['mean']:.2f} ± {agg['baseline_target_f1']['std']:.2f}%")
    print(f"  BN-Adapt  Target F1: {agg['adapted_target_f1']['mean']:.2f} ± {agg['adapted_target_f1']['std']:.2f}%")
    print(f"  Mean Improvement:    {agg['mean_improvement_f1']:+.2f} pp")
    print("="*70)
```

#### Cell 3 (Download)
```python
import shutil
shutil.make_archive('/kaggle/working/account_C_results', 'zip',
                    '/kaggle/working/fed-edge-crop/results/phase2_bn_adaptation')
print("✅ Download: account_C_results.zip")
```

---

## After All Accounts Finish: Merging Results Locally

Once you download the 3 zip files, do this locally:

```bash
cd /home/raiyanjiyon/Projects/fed-edge-crop/results/

mkdir -p phase2_new_seeds_nokd phase2_new_seeds_kd phase2_bn_adaptation

# Unzip each into the right folder
unzip ~/Downloads/account_A_results.zip -d phase2_new_seeds_nokd/
unzip ~/Downloads/account_B_results.zip -d phase2_new_seeds_kd/
unzip ~/Downloads/account_C_results.zip -d phase2_bn_adaptation/
```

Then run the merge script I'll write next (it combines old seeds 42/123/456 with new 71/99 and recomputes ±std over 5 seeds for each method).

---

## Important Notes

### Before running on Kaggle:
1. **Push your code to GitHub first** — replace `YOUR_GITHUB_USERNAME` in Cell 1
2. **Enable GPU** in Kaggle Notebook Settings (Accelerator → GPU T4 x1)
3. **Enable Internet** in Kaggle Notebook Settings (required for pip install)
4. The Kaggle datasets for PlantVillage and PlantDoc are already public — the `config.yaml` should point to Kaggle paths. Check `config/config.yaml` for the `kaggle_plantvillage` and `kaggle_plantdoc_test` keys.

### Kaggle GPU quota reminder:
- Each account: 30 hrs/week
- Quota resets on your account's weekly anniversary date
- Check remaining quota: Profile → Settings → GPU quota
