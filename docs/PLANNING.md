# 🌾 Fed-EdgeCrop: Privacy-Preserving Federated Learning for Lightweight Crop Disease Recognition on Edge Devices

> **Project Status**: SDLC Planning (Step 1) → Requirements tracked in `FEATURE.md` (Step 2)
>
> **Paper Goal (optional)**: Q2-ready applied ML/IoT paper via rigorous evaluation + reproducible repo.

---

## 0) One-page summary

**Goal:** Train a lightweight crop disease model collaboratively across distributed clients (farmers/edge nodes) using Federated Learning (FL), keeping images local while producing an edge-deployable student model.

**Core constraints:** limited bandwidth, non-IID client data, domain shift (lab → field), and edge compute/memory limits.

**Main deliverables:**
- Reproducible FL training + evaluation pipeline
- Teacher → student knowledge distillation (KD) for an edge model
- Communication + edge benchmarking report (at minimum: model size + latency; energy if hardware allows)

---

## 1) Scope decisions (lock these early)

These choices decide your datasets, metrics, baselines, and what “success” means.

### 1.1 Task (pick ONE for v1)
- [x] **Image classification** (single label per image)
- [ ] **Object detection** (bounding boxes + labels)

### 1.2 Edge evaluation (pick ONE for v1)
- [ ] **Simulated edge only** (report parameters/model size + CPU timings)
- [x] **At least one real device measurement** (report on-device latency/memory; energy if possible)

**Selected device for v1:** Samsung Galaxy A31 (Android).

### 1.3 Optimization focus (keep it minimal and ablatable)
- **Required:** knowledge distillation (teacher → student)
- **Pick at most ONE additional “edge/comm” lever for v1:**
	- [x] Quantization (e.g., PTQ INT8)
	- [ ] Structured pruning (channel pruning)
	- [ ] Sparse/Top-K update compression (communication reduction)
### 1.4 Communication efficiency (optional research lever)

**v1 Baseline (LOCKED):**
- No gradient compression; vanilla FedAvg/FedProx
- **Per-round communication:** 54 MB (10 clients × 5.4 MB MobileNetV3-Small student upload)
- **Total over 100 rounds:** 540 MB per client (~1 hour on 2 Mbps rural LTE, acceptable for overnight batch sync)
- **Convergence criterion:** 100 fixed rounds (no early stopping in v1; simplifies baseline)

**Optional Ablations (if time permits, add to FEATURE.md experiments):**

| Lever | Mechanism | Expected Impact | Status |
|------|-----------|-----------------|--------|
| **Top-K gradient sparsity** | Transmit only top 10%–50% of gradient values; zero out rest before upload | 54 MB/round → 27–5.4 MB/round (10%–90% reduction) | Optional; requires careful analysis on non-IID (FedProx only) |
| **Higher local epochs** | Increase from 5 to 10 epochs; reduces rounds needed to convergence | Potentially 100 rounds → 50–60 rounds; total comm: 270–324 MB | Optional; risk of client drift on non-IID (FedProx + monitoring required) |
| **Early stopping (target-domain validation)** | Stop FL when PlantDoc val set plateaus | Varies by accuracy target; could save 20–40 rounds if plateau early | Optional; requires PlantDoc validation split (increases data setup complexity) |

**Rationale for optional status:**
1. **10 clients is manageable:** 540 MB is not prohibitive for rural deployment (batch training OK).
2. **Scalability story (good for paper):** If v1 succeeds on 10 clients, optional ablations on sparsity show how to scale to 100+ clients without proportional cost (strong contribution claim).
3. **Non-IID risk:** All three levers can degrade accuracy under non-IID if not carefully tuned. Baseline (no compression, FedProx) ensures reproducibility; ablations isolate the effect of each lever.

**Decision:** Focus v1 on correctness + domain-shift reporting. If results are strong (+1.5 pp target-F1 achieved), *then* pursue sparsity ablations (10%, 50% Top-K) for final paper to demonstrate scalability.
---

## 2) Hypothesis (testable claim)

**Hypothesis:** Knowledge distillation in a federated learning setting improves **target-domain generalization** while reducing **edge deployment cost** (model size/latency) under **non-IID** client data, compared to standalone FL or standalone KD.

---

## 3) Contributions (what the paper/project claims)

This project is not “we combined FL + KD”. The deliverable is an analysis that answers a question.

1. **Systematic evaluation under domain shift:** quantify how FL behaves under lab → field shift, under both IID and non-IID client partitions.
2. **KD-based compression pipeline for edge deployment:** teacher→student setup that preserves accuracy while reducing model footprint.
3. **Trade-off analysis:** accuracy vs target accuracy vs communication cost vs edge efficiency (latency/model size), with ablations isolating each factor.

---

## 4) Core research gap & problem statement

Most existing crop disease recognition models are either:
1. **Too heavy** for low-power edge devices.
2. **Privacy-intrusive** (raw farm images uploaded to cloud).
3. **Lab-dependent** (good on clean datasets, weak in field).

**Research question:** *Can we achieve strong target-domain performance (field images) using privacy-preserving FL with a lightweight student model, and what are the measurable trade-offs between accuracy, communication cost, and edge efficiency under non-IID data?*

---

## 5) Data plan (lab → field) + non-IID simulation

### 5.1 Datasets ✅ LOCKED (Analysis Complete)

**Source (Lab):**
- **PlantVillage (color only):** 54,305 total images, 38 classes
- **After filtering for overlap:** 47,394 images (87.3%), 37 overlapping classes
- **Excluded:** Orange___Haunglongbing (5,507 imgs), Tomato___Target_Spot (1,404 imgs) — no PlantDoc equivalent

**Target (Semi-Field):**
- **PlantDoc (Cropped-Classification):** 2,922 total images
  - Train: 2,670 images (28 classes)
  - Test: 252 images (27 classes)
  - Domain: Internet-scraped field-like images (variable lighting, backgrounds, multi-leaf context)
- **Rationale:** Classification format ready-to-use; 87.3% class overlap with PlantVillage; represents realistic domain shift (lab → field-like)
- **Limitation:** Small test set (252 images) → report confidence intervals; use stratified k-fold validation

**Class Mapping Summary:**
- 36/38 PlantVillage classes map to PlantDoc equivalents
- Crops included: Apple, Blueberry, Cherry, Corn, Grape, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato
- Cross-domain evaluation possible for all mapped classes

### 5.2 Domain gap evaluation (required) ✅ LOCKED

**Baseline domain gap measurement (MANDATORY before FL):**
1. Train teacher (ViT-Base) on full PlantVillage (filtered, 47.4K images)
2. Evaluate on PlantDoc test set (252 images)
3. Record "Source-only macro-F1" (upper bound for how much KD can improve)
4. Report delta: PlantVillage train acc vs PlantDoc test acc (explicit domain shift estimate)
5. Expected gap: 15-25 pp (lab → field-like is substantial)

**Acceptance criterion:** Baseline gap must be ≥5 pp, otherwise KD benefit is unclear.

**Evaluation strategy:**
- Report **Source macro-F1** and **Target macro-F1** separately for every method
- Use macro-F1 (not accuracy) to handle class imbalance
- Use per-class F1 to identify which crops suffer most from domain shift

### 5.3 Non-IID client splits (required) ✅ LOCKED

**Non-IID mechanism: Dirichlet(α=0.1)**

**Setup:**
- Generate two client distributions:
  1. **IID baseline:** Each client gets balanced class distribution (sanity check)
  2. **Non-IID test:** Use Dirichlet(α=0.1) on PlantDoc train set (2,670 images) to create skewed per-client distributions
- **Number of clients:** 10 clients (each ~267 images on average, but skewed)
- **Per-client image count:** varies 100-350 images depending on Dirichlet sampling
- **Random seed:** Fixed seed for reproducibility (TBD in FEATURE.md)

**Rationale:** α=0.1 induces strong non-IID (standard in FL literature); 10 clients balances FL overhead vs client count.

### 5.4 Data management strategy (environment-agnostic) ✅ LOCKED

**Problem:** PlantVillage (5 GB) + PlantDoc (1 GB) = 6 GB total. Cannot train on local laptop CPU; must use cloud GPU. But uploading 6 GB to cloud is slow and wasteful.

**Solution: Hybrid strategy (local dev + cloud training)**

**Local Development (MSI Laptop, Ryzen 5500U, CPU-only):**
- Use `data/sample_subset/` (10 images per class, ~500 MB total)
- Folder structure mirrors full dataset: `sample_subset/color/Apple___Apple_scab/img_*.jpg`
- Purpose: Unit testing only (code validation, architecture checks, no GPU needed)
- Creation: `python scripts/create_sample_subset.py --seed 42 --per_class 10`
- Commit to Git: YES (lightweight, enables CI/testing for all contributors)

**Cloud Training (Kaggle - PREFERRED):**
- Use **Kaggle's built-in "Add Data" feature** (read-only mounts, no download/upload)
- PlantVillage mounted at: `/kaggle/input/plantvillage-dataset/color/`
- PlantDoc mounted at: `/kaggle/input/plantdoc-dataset/train/` (verify exact path on Kaggle)
- Dataset versions pinned: Document PlantVillage [Kaggle ID], PlantDoc [Kaggle ID] in metadata (reproducibility)
- Speed: ~10 seconds to load 6 GB (internal Kaggle network, much faster than download)

**Cloud Training (Colab - FALLBACK):**
- Option A: Copy datasets to Google Drive beforehand (if you have storage)
  - Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`
  - Load from Drive path: `/content/drive/My Drive/datasets/plantvillage/`
  - Speed: ~2-3 minutes (depends on Drive speed)
- Option B: Use Kaggle API directly (requires setup)
  ```python
  !kaggle auth login  # Requires ~/.kaggle/kaggle.json
  !kaggle datasets download -d username/plantvillage-dataset -p /tmp/
  ```
  - Speed: ~10-15 minutes (depends on Kaggle API throttle)

**Code (config.yaml - single source of truth):**
```yaml
data:
  local_sample_path: "./data/sample_subset"
  kaggle_plantvillage_path: "/kaggle/input/plantvillage-dataset"
  kaggle_plantdoc_path: "/kaggle/input/plantdoc-dataset"
  is_cloud: false  # Set to true in Kaggle/Colab notebooks
  dataset_version_pv: "plantvillage_kaggle_2024_v1"
  dataset_version_pd: "plantdoc_kaggle_2024_v1"
  sample_subset_seed: 42
```

**Code (data_loader.py pattern):**
```python
import os
from pathlib import Path
import yaml

def get_data_root(config, dataset_name):
    """Resolve dataset path based on environment."""
    if config['is_cloud']:
        if dataset_name == 'plantvillage':
            return Path(config['kaggle_plantvillage_path']) / 'color'
        elif dataset_name == 'plantdoc':
            return Path(config['kaggle_plantdoc_path'])
    else:
        return Path(config['local_sample_path'])

# Usage in training script:
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)['data']
pv_root = get_data_root(config, 'plantvillage')
pd_root = get_data_root(config, 'plantdoc')
```

**.gitignore (prevent accidental commits):**
```
# Full datasets (too large)
/data/plantvillage/
/data/plantdoc/

# Sample subset (KEEP - enable CI testing)
!/data/sample_subset/

# Cache, checkpoints
/models/checkpoints/
/results/
*.pyc
__pycache__/
```

**Reproducibility checklist:**
- [ ] Log dataset version + Kaggle/local path in `results/metadata.json`
- [ ] Pin random seeds for Dirichlet split (section 5.3)
- [ ] Document cloud platform (Kaggle/Colab), GPU type, CUDA version
- [ ] Save sample subset config (seed, classes, images per class) alongside results

**Decision:** Kaggle is strongly preferred (faster, no auth setup, large resource quota). Only use Colab if Kaggle notebooks hit runtime limits.

---

## 6) Method overview (baseline → full system)

### 6.1 Models
- **Teacher (cloud / strong):** ViT-Base (for reproducibility).
- **Student (edge / lightweight):** MobileNetV3-Small (default).

### 6.2 Knowledge distillation (required)
Student learns from teacher outputs (soft targets). KD must be ablated (on/off).

### 6.3 Federated learning (baseline first) ✅ LOCKED

**Baselines (both REQUIRED, not optional):**
- **FedAvg:** Vanilla averaging, standard baseline
- **FedProx:** Proximal term for non-IID stability (critical for strong non-IID results)

**Training setup:**
- **Number of rounds:** 100 rounds (communication budget; stop early if convergence detected)
- **Local epochs per round:** 5 local epochs per client
- **Batch size:** 32 (per client, matches mobile deployment)
- **Learning rate:** 0.01 (adaptive schedule TBD in FEATURE.md)

**Communication cost accounting:**
- Measure: MB per round (model upload + aggregation)
- MobileNetV3-Small FP32: ~5.4 MB per model
- Approximate per-round: 5.4 MB × 10 clients = 54 MB round-trip
- Total 100 rounds: ~540 MB per client (document explicitly in results)
- Realistic bandwidth (2 Mbps LTE): ~1 hour upload time for full FL run (acceptable for edge use)

### 6.4 One "sharp edge" (optional novelty lever) ✅ LOCKED

**Selected: Adaptive KD under non-IID (OPTIONAL ABLATION, not required contribution)**

**Formula:**
$$\mathcal{L} = \mathcal{L}_{\text{CE}}(y, p_s) + \lambda(x) \cdot T^2 \cdot \mathrm{KL}(\sigma(z_t/T) \| \sigma(z_s/T))$$

where:
- $\lambda(x) = 1 - H(\sigma(z_t))$ (teacher entropy-based confidence)
- $H$ = Shannon entropy; high entropy (uncertain) → low $\lambda$ (discount KD loss)
- $T$ = temperature parameter (TBD in FEATURE.md, typically 4-20)
- Benefit: Noisy/non-IID client samples don't over-trust uncertain teacher predictions

**Status:** Treated as **OPTIONAL ablation** (on/off) in experiments, not required contribution. If results show no improvement, can be removed.

**Rationale:** Under non-IID, some clients have label-scarce, noisy samples. Adaptive weighting prevents KD from hurting on uncertain samples.

---

## 7) Experiments (publication storyline)

Q2 papers need a narrative, not just a list.

### 7.1 Experiment storyline (what each section answers)
1. **Does FL work under non-IID?** (FedAvg IID vs non-IID)
2. **Does KD help at all?** (student with KD vs without KD)
3. **Does KD help specifically under domain shift?** (Source→Target results)
4. **What is the cost vs performance trade-off?** (accuracy vs comm vs size/latency)

### 7.2 Metrics
- If **classification**: top-1 accuracy, macro-F1 (recommended), per-class F1.
- If **detection**: mAP@0.5 and mAP@[.5:.95].

### 7.3 System metrics (recommended)
- **Communication:** MB per round, total upload per client, rounds-to-target metric.
- **Model footprint:** parameter count, model file size (MB).
- **Edge runtime:** latency (ms) and peak memory (MB) on the chosen device (Samsung Galaxy A31) or CPU baseline.

**Benchmarking procedure (must document in the paper/repo):**
1. Export student as `.tflite` (FP32) and `.tflite` (INT8).
2. Run on-device inference using the TensorFlow Lite `benchmark_model` tool via ADB.
3. Report: median latency (ms) over ≥100 runs, input size 224×224, batch=1, number of threads used, device model, Android version.

### 7.4 Minimum baseline set (must-have) ✅ LOCKED

- Centralized training on PlantVillage (no FL, upper bound)
- Local-only training on PlantDoc (no FL, no collaboration, lower bound)
- **FedAvg without KD** (FL baseline)
- **FedProx without KD** (FL baseline for non-IID stability)
- **Centralized KD** (teacher→student on PlantVillage, no FL) — optional but recommended
- **FedAvg + KD** (full method)
- **FedProx + KD** (full method with non-IID robust aggregation)

### 7.5 Ablations (must-have) ✅ LOCKED

**Required ablations (to isolate each factor):**
- [ ] **KD effect:** FedAvg ± KD (with/without)
- [ ] **Non-IID stability:** FedAvg vs FedProx (both on non-IID, both without KD first)
- [ ] **IID vs Non-IID:** FedAvg+KD on IID vs non-IID splits (domain shift depends on data distribution)
- [ ] **Adaptive KD:** FedProx+KD with/without adaptive weighting $\lambda(x)$ (optional, only if time permits)
- [ ] **Quantization impact:** Teacher FP32 vs INT8, Student FP32 vs INT8 (edge cost)
- [ ] **Source-only vs Cross-domain:** Train/eval on PlantVillage only vs PlantVillage→PlantDoc (domain gap effect)
- [ ] **Teacher model:** ViT-Base vs EfficientNet-B3 as teacher (justifies ViT choice if made)

### 7.6 Trade-off table (include in final report) ✅ TEMPLATE READY

| Method | Source (macro-F1) | Target (macro-F1) | Domain Gap | Model size (MB) | Comm/round (MB) | Total comm (MB) | Latency (ms) |
|-------|--------------:|--------------:|-------------:|----------------:|----------------:|----------------:|-------------:|
| Centralized (no FL) | TBD | TBD | Δ=TBD | 5.4 (FP32) | — | — | TBD |
| Local-only (no FL) | TBD | TBD | — | 5.4 (FP32) | 0 | 0 | TBD |
| FedAvg (IID) | TBD | TBD | Δ=TBD | 5.4 (FP32) | 54 | 5,400 | TBD |
| FedAvg (Non-IID) | TBD | TBD | Δ=TBD | 5.4 (FP32) | 54 | 5,400 | TBD |
| FedProx (Non-IID) | TBD | TBD | Δ=TBD | 5.4 (FP32) | 54 | 5,400 | TBD |
| FedAvg + KD (IID) | TBD | TBD | Δ=TBD | 1.5 (INT8) | 54 | 5,400 | TBD |
| FedAvg + KD (Non-IID) | TBD | TBD | Δ=TBD | 1.5 (INT8) | 54 | 5,400 | TBD |
| FedProx + KD (Non-IID) | TBD | TBD | Δ=TBD | 1.5 (INT8) | 54 | 5,400 | TBD |

**Notes:**
- Domain gap Δ = Source F1 - Target F1 (expected ~15-25 pp baseline)
- Model sizes: FP32 ≈5.4 MB (MobileNetV3-Small), INT8 ≈1.5 MB (after quantization)
- Comm/round: 54 MB = 10 clients × 5.4 MB student upload
- Total comm over 100 rounds: 54 × 100 = 5,400 MB ≈ 540 MB per client

---

## 8) Success criteria (definition of "done") ✅ LOCKED

These are the v1 targets chosen for a Q2-ready paper.

- **Target-domain macro-F1:** Full method (FedProx+KD) ≥ FedAvg (no KD) by **+1.5 pp** (absolute) on PlantDoc test set.
  - Rationale: Small test set (252 imgs) requires conservative target; +1.5 pp is achievable, statistically meaningful.
  
- **Domain gap reporting (MANDATORY):** Explicitly report Source (PlantVillage val) macro-F1 vs Target (PlantDoc test) macro-F1 for **every method**. Baseline domain gap (centralized PV→PlantDoc) must be ≥5 pp to justify KD.

- **Student footprint:** INT8 student model file size ≤ **10 MB** (MobileNetV3-Small achieves ~1.5 MB easily).

- **Edge runtime:** batch=1, 224×224 input, median latency ≤ **250 ms** per image on Samsung Galaxy A31 (document: Android version, number of threads, TensorFlow Lite benchmark tool).
  - Fallback: If device unavailable, CPU baseline on 4-core machine, report thread count.

- **Communication accounting (MANDATORY):** Report for all FL runs:
  - MB per round (upload model gradients)
  - Total MB per client over 100 rounds (~540 MB per client for MobileNetV3-Small)
  - Time to aggregation at 2 Mbps (realistic rural LTE)

- **Reproducibility:** One config-driven script reproduces all key tables. Save: seeds, hyperparams, data splits, model checkpoints, metrics.

---

## 9) Reproducibility specification (CRITICAL DETAILS) ✅ LOCKED for FEATURE.md

**These must be specified in FEATURE.md before implementation:**

### 9.1 Data splits & augmentation
- [ ] **Train/val/test ratio:** TBD (recommend 60/20/20 for PlantVillage, use PlantDoc test as-is)
- [ ] **Stratified split:** By crop type to avoid class imbalance
- [ ] **Augmentation pipeline:** 
  - Resize: 224×224 (standard for MobileNetV3)
  - Normalization: ImageNet stats (R,G,B means/stds)
  - Train augmentation: Random horizontal flip, color jitter, Gaussian blur
  - Test augmentation: Center crop only (deterministic)
- [ ] **Random seed strategy:** Fixed seed (e.g., 42) for all random operations (Dirichlet splits, train shuffles, weight init)

### 9.2 Federated learning setup
- [ ] **Non-IID Dirichlet seed:** Reproducible split generation script
- [ ] **Client sampling:** All 10 clients per round (no random sampling initially)
- [ ] **Optimizer:** SGD with momentum 0.9 (or Adam, TBD)
- [ ] **Learning rate schedule:** Constant vs decay (TBD in FEATURE.md)
- [ ] **Checkpoint strategy:** Save best model on target val set, EMA updates, or both?

### 9.3 Model training
- [ ] **Local development hardware:** Ryzen 5500U (CPU only, for code writing and unit testing)
- [ ] **Cloud training hardware:** Kaggle GPU (Tesla T4 or P100) OR Colab GPU/TPU
- [ ] **Framework & CUDA:** TensorFlow 2.x or PyTorch (auto-configured on cloud platform)
- [ ] **Batch size per client:** 32 (locked)
- [ ] **Teacher initialization:** Pretrained on ImageNet? From scratch? (TBD)
- [ ] **Student initialization:** From scratch, matches teacher architecture but smaller
- [ ] **KD temperature T:** Recommend 4-20, test in ablation (TBD)
- [ ] **KD weight in loss:** α×CE_loss + (1-α)×KD_loss, where α TBD (typical 0.5-0.7)

### 9.3b Development & Training Environment ✅ LOCKED

**Two-environment strategy (STANDARD for ML without local GPU):**

**Environment 1: Local Development (MSI Modern 14, Ryzen 5500U, no GPU)**
- Write code: VS Code
- Unit tests: CPU-only (fast for small tests)
- Data exploration: Local PlantVillage/PlantDoc subset
- Model architecture validation: CPU inference only
- Push to GitHub: All code ready for cloud

**Environment 2: Cloud Training (Kaggle/Colab)**
- Pull code from GitHub
- Mount datasets (Kaggle datasets or Colab Drive)
- **Training runs ONLY on cloud GPU** (Kaggle TPU/GPU, Colab GPU/TPU)
- Save results: CSV + model checkpoints → download locally or GitHub

**Code requirements to work on BOTH:**
- All paths relative or using `os.path.join()` (not hardcoded `/home/...`)
- Config file (YAML/JSON) specifies `data_path`, `batch_size`, `num_epochs` (no hardcoding)
- Requirements.txt pinned for reproducibility
- Model save/load agnostic to device (use `torch.load(..., map_location='cpu')` etc.)
- Logging to CSV (works on any OS/cloud provider)

### 9.4 Edge deployment
- [ ] **Export format:** TensorFlow Lite (.tflite)
- [ ] **Quantization calibration:** 500 random images from PlantVillage
- [ ] **Benchmark tool:** TensorFlow Lite benchmark_model (via ADB on Galaxy A31)
- [ ] **Benchmark settings:** num_runs=100, num_threads=4 (adjust per device cores)
- [ ] **Input specs:** Batch=1, 224×224, RGB, float32

### 9.5 Version control & code organization
- [ ] Git commit hash for exact reproducibility
- [ ] All configs in single YAML/JSON file (no hardcoded values)
- [ ] Seeds logged in results file
- [ ] Logging: Save all metrics, losses per round, per-client performance

## 10) Proposed repo structure (implementation map) ✅ LOCKED

```text
fed-edge-crop/
├── data/
│   ├── plantvillage/          # Source dataset (lab images)
│   ├── plantdoc/              # Target dataset (field-like images)
│   ├── data_splits.py         # Train/val/test split logic
│   └── class_mapping.json     # PlantVillage → PlantDoc label mapping
├── core/
│   ├── federated_server.py    # FedAvg & FedProx aggregation
│   ├── federated_client.py    # Local training with KD
│   ├── distillation_loss.py   # KD loss (standard + adaptive variants)
│   └── config.yaml            # All hyperparams (no hardcoding)
├── models/
│   ├── teacher_vit.py         # Teacher: ViT-Base (or EfficientNet-B3)
│   ├── student_mobilenet.py   # Student: MobileNetV3-Small
│   └── model_utils.py         # Load, save, export utilities
├── optimization/
│   ├── quantizer.py           # PTQ INT8 export to TFLite
│   └── pruning.py             # (Optional) channel pruning
├── deployment/
│   ├── edge_benchmarking.py   # TFLite latency/memory profiling
│   └── export_tflite.py       # Model export pipeline
├── evaluation/
│   ├── cross_domain_eval.py   # Source vs Target reporting
│   ├── metrics.py             # Macro-F1, per-class F1, domain gap
│   └── xai_interpretability.py # (Optional) Grad-CAM
├── experiments/
│   ├── train_baseline.py      # Centralized training
│   ├── train_fl.py            # FedAvg/FedProx training
│   ├── ablation_kd.py         # ±KD ablations
│   └── results_table.py       # Generate final trade-off table
├── requirements.txt           # Python deps (TF, torch, etc.)
├── README.md                  # Setup & run instructions
└── FEATURE.md                 # Step 2: Detailed requirements (IN PROGRESS)
```

- **Dataset/task mismatch (PlantVillage vs PlantDoc):** lock task in Section 1.1; if using PlantDoc for classification, define how labels/ROIs are derived.
- **Target-domain collapse:** include strong augmentation (lighting, blur, noise) and optionally small target fine-tuning; report it transparently.
- **Edge measurement availability:** if no device is available, downgrade the “real device” claim explicitly and publish CPU-baseline only (but this reduces credibility). Prefer borrowing any single device (Android phone, Raspberry Pi, Jetson).

---

## 11) Development & Deployment Workflow ✅ LOCKED

**Code Development → GitHub → Cloud Training → Results Pipeline:**

```
┌─────────────────────────────────────────────────────────────────┐
│ LOCAL DEVELOPMENT (MSI Modern 14, CPU only)                      │
│ • VS Code: Write code, unit tests (CPU)                          │
│ • Config: Single YAML for all environments                       │
│ • Data: Sample subset (100 images) for testing                   │
│ • Git: Commit & push to GitHub                                   │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ↓
┌──────────────────────────────────────────────────────────────────┐
│ GITHUB REPOSITORY                                                │
│ • All code, configs, requirements.txt                            │
│ • README with Kaggle/Colab setup instructions                    │
│ • NO data files (only .gitignore paths)                          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                   ┌───────────┴───────────┐
                   ↓                       ↓
        ┌──────────────────────┐  ┌────────────────────┐
        │ KAGGLE NOTEBOOK      │  │ GOOGLE COLAB       │
        │ • GPU/TPU access     │  │ • Free GPU/TPU     │
        │ • Native datasets    │  │ • Drive mount      │
        │ • 9-hour runtime     │  │ • 12-hour runtime  │
        └──────────────────────┘  └────────────────────┘
                   │                       │
                   └───────────┬───────────┘
                               ↓
                ┌─────────────────────────────────┐
                │ TRAINING OUTPUTS                 │
                │ • Model checkpoints (.pt/.h5)   │
                │ • Results CSV (metrics)          │
                │ • Logs (TensorBoard, wandb)     │
                │ • Download or version control   │
                └─────────────────────────────────┘
```

**Key Design Principles:**
1. **Code is environment-agnostic:** Works on laptop (CPU test), Kaggle (GPU training), Colab (GPU training)
2. **Config-driven:** Single `config.yaml` specifies `data_path`, `model_path`, `num_epochs`, `gpu_id`
3. **Relative paths:** All file paths relative to repo root (not `/home/...` absolute paths)
4. **Reproducibility:** All RNG seeds fixed in config, logged in output
5. **Cloud-ready:** `requirements.txt` pinned, no hardcoded credentials, uses environment variables

---

## 12) SDLC mapping (7 steps)

1. **Planning:** ✅ **COMPLETE** — this document (scope + hypothesis + experiment plan, all critical decisions locked)
2. **Requirements:** ⏳ **IN PROGRESS** — `FEATURE.md` (detailed specs, TBDs filled in)
3. **Design:** 📋 **QUEUED** — architecture + interfaces (server/client/model/config)
4. **Implementation:** 📋 **QUEUED** — training pipeline + FL simulator + KD + quantization
5. **Testing/Validation:** 📋 **QUEUED** — reproducibility + metrics sanity checks + key ablations
6. **Deployment:** 📋 **QUEUED** — export student model + edge benchmark script
7. **Maintenance:** 📋 **QUEUED** — documentation, configs, experiment logs

---

## 13) Final Checklist: Ready for Step 2 (FEATURE.md)? ✅ GO

| Item | Status | Details |
|------|--------|---------|
| **Task** | ✅ LOCKED | Classification (not detection) |
| **Device** | ✅ LOCKED | Samsung Galaxy A31 (Android) |
| **Dataset Source** | ✅ LOCKED | PlantVillage (54,305 images, 38 classes) |
| **Dataset Target** | ✅ LOCKED | PlantDoc (2,922 images, 28 classes, 87.3% overlap) |
| **Teacher Model** | ✅ LOCKED | ViT-Base (or EfficientNet-B3 if ablated) |
| **Student Model** | ✅ LOCKED | MobileNetV3-Small |
| **Edge Optimization** | ✅ LOCKED | Quantization (PTQ INT8); pruning optional |
| **Knowledge Distillation** | ✅ LOCKED | Standard + Adaptive (optional ablation) |
| **FL Algorithm** | ✅ LOCKED | FedAvg + FedProx (both required baselines) |
| **Non-IID Mechanism** | ✅ LOCKED | Dirichlet(α=0.1) with 10 clients |
| **Communication Rounds** | ✅ LOCKED | 100 rounds, ~540 MB per client total |
| **Domain Gap Reporting** | ✅ LOCKED | Mandatory: Source F1 vs Target F1 per method |
| **Success Criteria** | ✅ LOCKED | +1.5 pp target F1, ≤10 MB, ≤250 ms, communication tracked |
| **Ablations** | ✅ LOCKED | KD, FedProx, IID, Adaptive KD, quantization, teacher model |
| **Reproducibility Gaps** | ✅ LOCKED | TBDs identified; will be filled in FEATURE.md |
| **Repo Structure** | ✅ LOCKED | Modular, config-driven, all components defined |

---

## 14) Next Action: Draft FEATURE.md (Step 2)

**Goal:** Fill in all remaining TBDs with exact specifications.

**Timeline:** This week (by May 3, 2026)

**TBDs to resolve in FEATURE.md:**
```
- [ ] Train/val/test split strategy (60/20/20 or custom?)
- [ ] Augmentation pipeline (exact transforms, parameters)
- [ ] Random seed for reproducibility (recommend: 42)
- [ ] Optimizer & learning rate schedule (SGD momentum 0.9? Adam?)
- [ ] Teacher initialization (ImageNet pretrained or scratch?)
- [ ] KD temperature T (recommend: ablate 4-20)
- [ ] KD loss weight α (recommend: ablate 0.5-0.7)
- [ ] Benchmark hardware specs (GPU? CPU? CUDA version?)
- [ ] TFLite quantization calibration data (500 random PV images)
- [ ] Galaxy A31 benchmark settings (num_runs, num_threads)
```

**Rationale:** Step 1 (Planning) established WHAT and WHY. Step 2 (Requirements/FEATURE.md) will establish HOW and WHERE for every decision.
 