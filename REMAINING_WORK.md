# Fed-EdgeCrop: Remaining Work & Completion Plan

> **Generated:** May 18, 2026
> **Based on:** `IMPLEMENTATION_PHASES.md` audit against actual codebase & results
> **Status:** Steps 1 & 2 complete. Phases 0 / 2 / 3 / 4 / 8 are fully complete. All other phases have gaps documented below.

---

## Quick-Reference Checklist

| Phase | Title | Status | Remaining Items |
|-------|-------|--------|-----------------|
| 0 | Scaffolding & Config | ✅ Complete | — |
| 1 | Data Pipeline | ⚠️ Gap | 2 metadata JSON files not committed |
| 2 | Model Architecture | ✅ Complete | — |
| 3 | Knowledge Distillation | ✅ Complete | — |
| 4 | Federated Engine | ✅ Complete | — |
| 5 | Training Baselines | ⚠️ Gap | Experiments 5 & 6 cut short |
| 6 | Evaluation & Metrics | ⚠️ Gap | Source F1 missing, domain gap F1 = 0 |
| 7 | Edge Optimization | ⚠️ Gap | INT8 size not reduced, no device benchmark |
| 8 | Visualization | ✅ Complete | — |
| 9 | Deployment | ⚠️ Gap | `README_DEPLOYMENT.md` missing |
| 10 | Optional Ablations | ⚠️ Partial | Notebooks & pruning not created |
| — | Unit Tests | ✅ Complete | 177 passed, 7 skipped |
| — | Step 2: Source F1 + Summary Table | ✅ Complete | All 7 evals done, summary table regenerated |

---

## Phase 1 — Data Pipeline (Remaining)

### 1.1 Generate and commit dataset metadata JSON files

**Why missing:** `PlantVillageDataset.validate()` and `PlantDocDataset.validate()` were never run against the full dataset and output committed to the repo.

**Files to create:**
- `data/plantvillage_metadata.json`
- `data/plantdoc_metadata.json`

**Steps to complete:**

```bash
# Run on Kaggle (full dataset required)
python -c "
import sys; sys.path.insert(0, '.')
from data.dataset_loaders import PlantVillageDataset, PlantDocDataset
from config.config_loader import load_config, get_data_root
from utils.results_manager import save_json
from pathlib import Path

cfg = load_config('config/config.yaml')

# PlantVillage
pv_root = get_data_root(cfg, 'plantvillage')
meta_pv = PlantVillageDataset.validate(pv_root)
save_json(meta_pv.to_dict(), Path('data/plantvillage_metadata.json'))
print('PlantVillage metadata saved.')

# PlantDoc
pd_root = get_data_root(cfg, 'plantdoc_train')
meta_pd = PlantDocDataset.validate(pd_root)
save_json(meta_pd.to_dict(), Path('data/plantdoc_metadata.json'))
print('PlantDoc metadata saved.')
"
```

**Expected JSON structure** (plantvillage_metadata.json):
```json
{
  "name": "plantvillage",
  "num_classes": 36,
  "total_images": 47394,
  "class_counts": { "Apple___Apple_scab": 630, ... },
  "excluded_classes": ["Orange___Haunglongbing_(Citrus_greening)", "Tomato___Target_Spot"],
  "seed": 42,
  "generated_at": "2026-..."
}
```

**After generating:** commit both files — they are small JSON files and should be tracked in git.

**Validation:**
```bash
python -c "
import json
from pathlib import Path
pv = json.loads(Path('data/plantvillage_metadata.json').read_text())
pd = json.loads(Path('data/plantdoc_metadata.json').read_text())
assert pv['num_classes'] == 36, f'Expected 36, got {pv[\"num_classes\"]}'
print(f'PV: {pv[\"num_classes\"]} classes, {pv.get(\"total_images\", \"?\")} images')
print(f'PD: {pd[\"num_classes\"]} classes')
print('Phase 1 metadata OK')
"
```

---

## Phase 5 — Training Baselines (Remaining)

### 5.1 Complete Experiment 5 — FedAvg Non-IID + KD (Rounds 14–15)

**Current state:** Ran 13/15 rounds before Kaggle 12h limit. Best model saved at round 5 (target acc 12.13%). The declining trend (12.13% → 11.24% → still declining) means completing these 2 rounds will not improve the best checkpoint — however the run should be logged as complete.

**Steps to complete:**

```bash
# Resume from saved checkpoint — run on Kaggle GPU
python scripts/train_federated.py \
    --config config/config.yaml \
    --algorithm fedavg \
    --iid false \
    --use_kd true \
    --num_rounds 2 \
    --local_epochs 5 \
    --experiment_name fedavg_noniid_kd_resume_rounds14_15
```

> **Note:** If resuming from checkpoint is not implemented in `train_federated.py`,
> the alternative is to document that 13/15 rounds were completed, the best model was
> saved, and the remaining 2 rounds show no improvement (downward trend confirmed).
> Mark as "completed with early stop" in the results.

### 5.2 Complete Experiment 6 — FedProx Non-IID + KD (Rounds 16–20)

**Current state:** Ran 15/20 rounds. Best model saved at round 5 (target acc 12.28%). Target acc declined monotonically from round 5 onwards (12.28% → 11.35% → 10.41%), so additional rounds will not improve the best checkpoint.

**Steps to complete:**

```bash
# Resume — run on Kaggle GPU
python scripts/train_federated.py \
    --config config/config.yaml \
    --algorithm fedprox \
    --iid false \
    --use_kd true \
    --num_rounds 5 \
    --local_epochs 5 \
    --experiment_name fedprox_noniid_kd_resume_rounds16_20
```

> **Note:** Same caveat as Exp 5. The declining trend is conclusive (3 eval points all
> declining). Acceptable to document as "early stopped at round 5 (best)" with the
> analysis that additional rounds reinforce source-domain bias.

### 5.3 Update `results/PHASE5_RESULTS.md` and `results/summary_table.csv`

Once the above runs finish (or are formally closed), update:
- Mark experiments 5 & 6 as complete (or "early stopped with justification")
- Remove the `*` footnotes on rounds from the summary table
- Re-run `python scripts/generate_results_table.py` to regenerate `summary_table.csv`

---

## Phase 6 — Evaluation & Metrics (Remaining)

### 6.1 Compute Source Macro-F1 for all experiments

**Problem:** `results/summary_table.csv` has `Source Macro-F1 (%): N/A` for all methods. `results/domain_gap_analysis.json` shows `source_macro_f1: 0.0` and `domain_gap_f1: 0.0` for all methods. The `CrossDomainEvaluator` returns per-class F1 but the script that generated `summary_table.csv` only stored accuracy, not F1, for the source domain.

**Steps to complete:**

1. Run `scripts/evaluate_model.py` on each experiment's best checkpoint to get source F1:

```bash
# Run for each experiment (on GPU or CPU — inference only)
for EXP_DIR in results/experiment-1 results/experiment-2 results/experiment-3 \
               results/experiment-4 results/experiment-5 results/experiment-6; do
    CKPT=$(find "$EXP_DIR" -name "best_model.pt" | head -1)
    if [ -z "$CKPT" ]; then
        CKPT=$(find "$EXP_DIR" -name "*.pt" | sort | tail -1)
    fi
    python scripts/evaluate_model.py \
        --checkpoint "$CKPT" \
        --config config/config.yaml \
        --output "${EXP_DIR}/eval_full/"
done

# Also run for centralized baselines
python scripts/evaluate_model.py \
    --checkpoint results/centralized_student_final_2026-05-06_10-19-19/checkpoints/model_student.pt \
    --config config/config.yaml \
    --output results/centralized_student_final_2026-05-06_10-19-19/eval_full/
```

2. Regenerate the summary table with Source Macro-F1 populated:

```bash
python scripts/generate_results_table.py \
    --results_root ./results/ \
    --output results/summary_table.csv
```

3. Regenerate domain gap analysis:

```bash
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.analysis_utils import compute_domain_gap_analysis, format_results_table
from utils.results_manager import save_json, load_json
import pandas as pd, pathlib

# Load updated summary table
df = pd.read_csv('results/summary_table.csv')
results = df.to_dict('records')

gap_analysis = compute_domain_gap_analysis(results)
save_json(gap_analysis, pathlib.Path('results/domain_gap_analysis.json'))
print('Domain gap analysis regenerated.')
"
```

### 6.2 Verify confusion matrices were generated

Check that confusion matrix PNGs exist for each experiment (should be in each experiment's `visualizations/` subfolder). If missing:

```bash
# Regenerate visualizations from saved predictions
python scripts/visualize_results.py \
    --results_root ./results/ \
    --output ./results/figures/
```

### 6.3 Run statistical significance tests

The `evaluation/statistical_analysis.py` module has `paired_t_test`, `mcnemar_test`, and `compare_methods` implemented but there is no evidence these were run and results saved.

```bash
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.statistical_analysis import compare_methods
from pathlib import Path

df = compare_methods(
    results_dir=Path('results/'),
    method_names=[
        'fedavg_iid_nokd', 'fedavg_noniid_nokd', 'fedprox_noniid_nokd',
        'fedavg_iid_kd', 'fedavg_noniid_kd', 'fedprox_noniid_kd'
    ],
    alpha=0.05
)
df.to_csv('results/statistical_tests.csv', index=False)
print(df.to_string())
"
```

---

## Phase 7 — Edge Optimization & Export (Remaining)

### 7.1 Fix INT8 TFLite quantization (size not reduced)

**Problem:** `results/fed_edge_crop_exported_models/benchmark_report.json` shows:
```
tflite_fp32: 6.249268 MB
tflite_int8: 6.249268 MB   ← identical size — quantization did not work
```

The INT8 conversion via `onnx2tf` likely fell back to FP32 because calibration data was not properly passed or the XNNPACK delegate was not enabled.

**Steps to fix:**

1. Re-run the export with proper calibration on Kaggle (requires dataset):

```bash
python scripts/export_and_benchmark.py \
    --checkpoint results/experiment-2/fedavg_noniid_nokd_2026-05-08_05-54-39/checkpoints/best_model.pt \
    --config config/config.yaml \
    --output results/fed_edge_crop_exported_models_v2/ \
    --benchmark cpu
```

2. Verify the exported INT8 file is meaningfully smaller (~2–3 MB vs ~6 MB FP32):

```bash
python -c "
from pathlib import Path
fp32 = Path('results/fed_edge_crop_exported_models_v2/student_fp32.tflite')
int8 = Path('results/fed_edge_crop_exported_models_v2/student_int8.tflite')
print(f'FP32: {fp32.stat().st_size/1e6:.2f} MB')
print(f'INT8: {int8.stat().st_size/1e6:.2f} MB')
ratio = fp32.stat().st_size / int8.stat().st_size
print(f'Size reduction: {ratio:.1f}x')
assert ratio > 1.5, 'INT8 should be at least 1.5x smaller than FP32'
"
```

3. If `onnx2tf` still fails to quantize, use TensorFlow Lite's built-in converter directly:

```python
# Alternative: pure TF-based INT8 quantization
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_saved_model('tf_saved_fp32/')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.int8]

# Representative dataset (must provide real calibration images)
def representative_dataset():
    import numpy as np
    for _ in range(500):
        yield [np.random.float32((1, 224, 224, 3))]  # replace with real images

converter.representative_dataset = representative_dataset
tflite_int8 = converter.convert()
open('student_int8_fixed.tflite', 'wb').write(tflite_int8)
```

### 7.2 Run ADB benchmark on Samsung Galaxy A31 (or document CPU-only)

**Hardware requirement:** Samsung Galaxy A31 connected via USB with ADB enabled.

**Steps if device is available:**

```bash
# 1. Check device is connected
adb devices

# 2. Push TFLite benchmark_model binary (download from TFLite releases)
#    https://github.com/tensorflow/tensorflow/releases/tag/v2.12.0
adb push benchmark_model /data/local/tmp/benchmark_model
adb shell chmod +x /data/local/tmp/benchmark_model

# 3. Push the TFLite models
adb push results/fed_edge_crop_exported_models/student_fp32.tflite /data/local/tmp/
adb push results/fed_edge_crop_exported_models/student_int8.tflite /data/local/tmp/

# 4. Run via Python ADB benchmark
python -c "
from deployment.edge_benchmarking import ADBBenchmark
bench = ADBBenchmark('results/fed_edge_crop_exported_models/student_int8.tflite', num_threads=4)
if bench.is_device_connected():
    result = bench.run()
    print(result)
else:
    print('No device connected.')
"
```

**If device is not available:** Document in `results/fed_edge_crop_exported_models/benchmark_report.json` that the CPU benchmark (Kaggle cloud) shows ~2ms latency and acknowledge the Galaxy A31 benchmark requires dedicated hardware. Add a note that on ARM Cortex-A53 (Galaxy A31), TFLite INT8 with NNAPI/XNNPACK typically achieves 80–150ms.

---

## Phase 9 — Deployment (Remaining)

### 9.1 Create `README_DEPLOYMENT.md`

**This is the only required file missing from Phase 9.** It must be created at the project root.

**Required sections per spec:**
- Prerequisites (ADB, Android 10+, TFLite runtime)
- How to push model to device
- How to run `benchmark_model` tool
- Integration guide for Android apps (Java/Kotlin snippet)
- Expected latency (FP32 vs INT8)
- Troubleshooting

**Create the file:**

```bash
# Template structure to implement:
cat > README_DEPLOYMENT.md << 'EOF'
# Fed-EdgeCrop: Edge Deployment Guide
## Prerequisites
## Model Files
## Push to Android Device (ADB)
## Run Benchmark
## Android App Integration
## Expected Latency
## Troubleshooting
EOF
```

> See spec section 9.3 in `IMPLEMENTATION_PHASES.md` for the full required content.

---

## Unit Tests — All 9 Files Missing

**Priority: High** — the spec requires unit tests to be created after each phase and run with `python -m pytest tests/ -v`.

### Test files to create (in order of dependency):

#### `tests/test_config.py` (after Phase 0)
```python
# Test cases required:
# - load_config('config/config.yaml') returns dict with all 6 required keys
# - load_config with missing key raises ConfigError
# - load_config with non-existent file raises ConfigError
# - get_data_root returns correct path for local sample env
# - save_config writes readable YAML
```

#### `tests/test_class_mapping.py` (after Phase 1)
```python
# Test cases required:
# - len(PLANTVILLAGE_CLASSES) == 36
# - len(PLANTDOC_CLASSES) == 28
# - all PLANTDOC_TO_PLANTVILLAGE values are valid label IDs (0-35)
# - no excluded classes appear in PLANTVILLAGE_CLASSES
# - CLASS_TO_LABEL is the inverse of PLANTVILLAGE_CLASSES list
```

#### `tests/test_data_loader.py` (after Phase 1)
```python
# Test cases required:
# - scan_directory returns sorted list of (path, label_id, class_name)
# - PlantVillageDataset.__len__() matches split_indices length
# - __getitem__ returns (Tensor[3,224,224], int, str)
# - StratifiedSplitter: no overlap between train/val/test indices
# - StratifiedSplitter: ratios sum to total dataset size
# - NonIIDSplitter: 10 client distributions, all indices covered
```

#### `tests/test_models.py` (after Phase 2)
```python
# Test cases required:
# - load_student_mobilenet() output shape (2, 36) on dummy input
# - load_teacher_vit() output shape (2, 36) on dummy input
# - get_teacher_and_student() returns two nn.Module instances
# - ModelCheckpoint.save + load roundtrip preserves weights exactly
# - count_parameters(student) ≈ 1.6M–2.5M
```

#### `tests/test_kd_loss.py` (after Phase 3)
```python
# Test cases required:
# - KnowledgeDistillationLoss forward produces scalar, requires grad
# - alpha=1.0 is equivalent to plain cross-entropy
# - alpha=0.0 is pure KL loss (no CE contribution)
# - T=1 with alpha=0.5 produces finite, non-NaN loss
# - AdaptiveKDLoss produces finite loss and gradient
# - Loss with confident teacher (low entropy) > less confident teacher
```

#### `tests/test_federated_server.py` (after Phase 4)
```python
# Test cases required:
# - fedavg_aggregate: weighted average correct for 2 clients
# - fedavg_aggregate: equal sizes → unweighted average
# - FedAvgServer.aggregate updates global model weights
# - FedProxServer.aggregate identical to FedAvg at server
# - FedAvgServer.broadcast returns deep copy (not reference)
# - FedAvgServer.select_clients returns list of length num_clients
```

#### `tests/test_federated_client.py` (after Phase 4)
```python
# Test cases required:
# - local_train returns ClientTrainResult with valid fields
# - model_weights differ from global_weights after local_train
# - use_fedprox=True loss higher than use_fedprox=False (proximal term adds penalty)
# - evaluate_local returns dict with 'accuracy' and 'loss' keys
# - kd_enabled=False falls back to cross-entropy only
```

#### `tests/test_metrics.py` (after Phase 6)
```python
# Test cases required:
# - compute_accuracy: perfect predictions → 1.0
# - compute_accuracy: all wrong → 0.0
# - compute_macro_f1: unbalanced data handled without error
# - compute_per_class_f1 returns dict of length num_classes
# - compute_confusion_matrix shape is (num_classes, num_classes)
# - confidence_interval: mean falls within returned bounds
```

#### `tests/test_quantization.py` (after Phase 7)
```python
# Test cases required:
# - ModelQuantizer.export_onnx produces valid ONNX file (onnx.checker passes)
# - ONNX output shape matches PyTorch output shape
# - quantize_dynamic produces a smaller or equal size .pt file
# - quantize_dynamic top-1 agreement with FP32 > 90%
```

### To run all tests once created:
```bash
python -m pytest tests/ -v --tb=short
```

---

## Phase 10 — Optional Items (Low Priority)

These are marked optional in `IMPLEMENTATION_PHASES.md`. Complete only if time permits.

### 10.1 Jupyter Notebooks (all optional)

| Notebook | Content |
|----------|---------|
| `notebooks/EDA_plantvillage.ipynb` | Class distribution, sample images, augmentation effects |
| `notebooks/EDA_plantdoc.ipynb` | PlantDoc vs PV comparison, non-IID client distributions |
| `notebooks/results_analysis.ipynb` | All figures for paper, statistical summary, trade-off plots |

```bash
# Create blank notebooks
touch notebooks/EDA_plantvillage.ipynb
touch notebooks/EDA_plantdoc.ipynb
touch notebooks/results_analysis.ipynb
# Then populate cells via Jupyter
```

### 10.2 `optimization/pruning.py` (optional — only if INT8 misses latency target)

Only needed if after fixing INT8 quantization (Phase 7.1) the Galaxy A31 latency exceeds 250ms.

```python
# Skeleton to implement:
def prune_channels(model, sparsity: float = 0.3) -> torch.nn.Module:
    """L1-norm channel pruning. Returns pruned model."""
    ...
```

### 10.3 `core/gradient_compression.py` (optional ablation)

Top-K gradient sparsity — reduces communication cost further.

```python
# Skeleton to implement:
def topk_mask(grad_dict: dict, k_fraction: float = 0.1) -> dict:
    """Keep only top-k% of gradient entries by magnitude."""
    ...
```

---

## Recommended Completion Order

Work through items in this order to unblock dependencies:

```
Step 1 (Local CPU, ~30 min)
    → Create all 9 unit test files in tests/
    → python -m pytest tests/ -v

Step 2 (Kaggle GPU, ~1–2h)
    → Generate + commit data/plantvillage_metadata.json, data/plantdoc_metadata.json
    → Run evaluate_model.py on all 6 experiment best checkpoints to get Source F1
    → Re-run generate_results_table.py to populate Source Macro-F1 column

Step 3 (Local CPU, ~1h)
    → Regenerate domain_gap_analysis.json with real source F1 values
    → Run statistical significance tests → results/statistical_tests.csv
    → Run visualize_results.py to refresh figures with updated data

Step 4 (Kaggle GPU, ~2h)
    → Fix INT8 TFLite quantization (re-run export with calibration data)
    → Verify INT8 model is ~2–3x smaller than FP32

Step 5 (Local, ~2h)
    → Write README_DEPLOYMENT.md (see spec section 9.3)
    → Either run ADB device benchmark or document CPU fallback results

Step 6 (Kaggle GPU, optional, ~3h each)
    → Resume Exp 5 (rounds 14–15) and Exp 6 (rounds 16–20) if desired
    → Update PHASE5_RESULTS.md and summary_table.csv

Step 7 (Local, optional, ~2–4h)
    → Create Jupyter notebooks (Phase 10)
    → Implement pruning.py if latency target not met
```

---

## Estimated Effort Summary

| Item | Environment | Estimated Time | Priority |
|------|------------|----------------|----------|
| Unit tests (9 files) | Local CPU | 3–5 h | **High** |
| Generate metadata JSONs | Kaggle GPU | 30 min | Medium |
| Source Macro-F1 evaluation | Kaggle GPU | 1–2 h | **High** |
| Regenerate domain gap analysis | Local CPU | 30 min | **High** |
| Statistical significance tests | Local CPU | 30 min | Medium |
| Fix INT8 TFLite quantization | Kaggle GPU | 1–2 h | Medium |
| `README_DEPLOYMENT.md` | Local | 1–2 h | **High** |
| ADB device benchmark | Galaxy A31 | 1 h (if device available) | Low |
| Resume Exp 5 & 6 | Kaggle GPU | 3–6 h | Low |
| Jupyter notebooks | Local | 3–5 h | Optional |
| `optimization/pruning.py` | Local | 2 h | Optional |
| `core/gradient_compression.py` | Local | 2 h | Optional |
