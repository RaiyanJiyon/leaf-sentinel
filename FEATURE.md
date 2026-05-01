# Fed-EdgeCrop Feature Specifications (SDLC Step 2)

> **Document Version:** 1.0 (May 1, 2026)  
> **Status:** REQUIREMENTS PHASE  
> **Next Step:** Design & Architecture (Step 3)

---

## Executive Summary

This document translates [PLANNING.md](PLANNING.md) (SDLC Step 1) into concrete, prioritized feature specifications following industry ML engineering standards. All critical TBDs from Planning are resolved with technical justifications.

**Core Thesis:** Federated learning + knowledge distillation achieves strong target-domain (field) generalization on edge devices under non-IID data with measurable trade-off analysis.

**Success Definition:** FedProx+KD improves target macro-F1 by **+1.5 pp** vs. FedAvg baseline on PlantDoc test set, with student model ≤10 MB and ≤250 ms latency on Samsung Galaxy A31.

---

## 1. Feature Hierarchy & Priority Matrix

| Priority | Category | Feature Count | Dependency | Status |
|----------|----------|---------------|----|--------|
| **P0 (Critical)** | Data Pipeline | 5 | None | TODO |
| **P0 (Critical)** | Model Architecture | 4 | P0 Data | TODO |
| **P0 (Critical)** | Federated Learning Engine | 6 | P0 Models | TODO |
| **P0 (Critical)** | Knowledge Distillation | 3 | P0 FL + Models | TODO |
| **P1 (Core)** | Edge Optimization | 3 | P0 Models | TODO |
| **P1 (Core)** | Evaluation & Metrics | 5 | P0 FL + KD | TODO |
| **P2 (Polish)** | Reproducibility & Config | 4 | All P0/P1 | TODO |
| **P2 (Polish)** | Deployment & Benchmarking | 3 | P1 Optimization | TODO |

---

## 2. Feature Specifications by Category

### **CATEGORY: Data Pipeline (P0 - CRITICAL)**

#### **FEATURE 2.1: Source Dataset (PlantVillage) Preparation**

**Description:** Load, validate, and organize PlantVillage color images for federated training.

**User Story:**  
As a researcher, I need to load the PlantVillage dataset (47,394 filtered images, 37 classes) in a reproducible manner so that I can train a federated learning model with consistent, traceable data.

**Acceptance Criteria:**
- [ ] Load all PlantVillage color images from `/plantvillage dataset/color/` directory
- [ ] Filter to 37 overlapping classes (exclude Orange___Haunglongbing, Tomato___Target_Spot)
- [ ] Generate mapping: class folder name → canonical label ID (0-36)
- [ ] Verify total image count = 47,394 with per-class breakdown documented
- [ ] Cache metadata in `data/plantvillage_metadata.json` (class counts, min/max images per class)
- [ ] Implement deterministic loading (PIL Image, fixed seed for shuffling)
- [ ] Return: List of (image_path, label_id, class_name) tuples

**Specifications:**
- **Input:** `/plantvillage dataset/color/*/[image_files].jpg`
- **Output:** `data/plantvillage_metadata.json` + in-memory dataset loader
- **Format:** RGB JPEG, variable sizes (min: 100×100, max: 3000×3000)
- **Preprocessing:** Resize to 224×224 (ImageNet standard for MobileNetV3/ViT)
- **Validation:** Verify no duplicates (hash-based), no corrupted images
- **Seed:** `42` (locked for reproducibility)

**Dependencies:** None

**Effort:** Medium (2-3 days implementation + validation)

---

#### **FEATURE 2.2: Target Dataset (PlantDoc) Preparation**

**Description:** Load, validate, and organize PlantDoc images for domain-shift evaluation.

**User Story:**  
As a researcher, I need to load the PlantDoc dataset (2,922 field-like images, 28 classes) with proper train/test splits to evaluate cross-domain generalization.

**Acceptance Criteria:**
- [ ] Load all PlantDoc images from `/platdoc dataset/` directory structure
- [ ] Identify actual train/test split in directory (or create if needed): recommend 90/10 for train/test
- [ ] Map PlantDoc labels → PlantVillage canonical IDs (27 overlapping classes after merge)
- [ ] Generate `data/plantdoc_metadata.json`: per-class counts, per-set splits
- [ ] Verify minimum 50 images per class in train split (stratified sampling)
- [ ] Create validation split: 20% of train → train/val 80/20 split (reproducible)
- [ ] Return: train/val/test loaders with (image, label, crop_type) tuples

**Specifications:**
- **Input:** `/platdoc dataset/train/` and `/platdoc dataset/test/` (or adjust per actual structure)
- **Output:** `data/plantdoc_metadata.json` + train/val/test loaders
- **Train size:** ~2,400 images (after 10% holdout for test)
- **Val size:** ~480 images (20% of train)
- **Test size:** ~252 images (official PlantDoc test, locked)
- **Validation:** Stratified split by crop type, no label leakage
- **Seed:** `42`

**Dependencies:** FEATURE 2.1 (class mapping)

**Effort:** Medium (2-3 days)

---

#### **FEATURE 2.3: Train/Val/Test Split Strategy**

**Description:** Implement reproducible, stratified data splits for centralized and federated training.

**User Story:**  
As a researcher, I need deterministic train/val/test splits that prevent label leakage and are stratified by class/crop type so that experimental results are reproducible and comparable.

**Acceptance Criteria:**
- [ ] **Centralized (PlantVillage):** 60% train (28,436), 20% val (9,479), 20% test (9,479)
  - Stratified by class to maintain class distribution
  - No image overlap between splits
- [ ] **Federated clients (PlantDoc train subset):** 2,670 images split across 10 clients
  - IID split: uniform distribution of all classes to each client
  - Non-IID split: Dirichlet(α=0.1) sampler for class skew
  - Per-client: ~267 images avg (range: ~100-350 depending on Dirichlet draw)
- [ ] **Cross-domain validation:** Use PlantDoc validation set (480 images) as held-out target domain
- [ ] Implement `data/data_splitter.py`: functions for IID/non-IID/stratified splits
- [ ] Log split details: split method, seed, per-client class distributions to `results/data_split_log.json`
- [ ] Verify no overlap: hash-check train ∩ val = ∅, test ∩ (train ∪ val) = ∅

**Specifications:**
- **Random seed:** `42` (fixed)
- **Dirichlet non-IID:**
  - α = 0.1 (strong non-IID, standard in FL literature)
  - num_clients = 10
  - Sample per-client class distribution from Dirichlet
- **Stratification:** Group by crop type (Apple, Corn, Tomato, etc.), then split
- **Reproducibility:** Save per-client sample IDs to enable exact reproduction

**Dependencies:** FEATURE 2.1, 2.2

**Effort:** Medium (2-3 days)

---

#### **FEATURE 2.4: Data Augmentation Pipeline**

**Description:** Implement consistent, configurable data augmentation for train/val/test phases.

**User Story:**  
As a researcher, I need a modular augmentation pipeline that applies aggressive training augmentation and deterministic test augmentation so that the model learns robust, generalizable features while test metrics remain stable.

**Acceptance Criteria:**
- [ ] **Train augmentation:**
  - Resize to 224×224 (deterministic)
  - Random horizontal flip (p=0.5)
  - Random color jitter (brightness=0.2, contrast=0.2, saturation=0.2)
  - Random Gaussian blur (kernel size: 3-5, σ: 0.5-1.5)
  - Random rotation (±15°)
  - ImageNet normalization (R,G,B means: [0.485, 0.456, 0.406], stds: [0.229, 0.224, 0.225])
- [ ] **Val/Test augmentation:**
  - Resize to 224×224
  - Center crop (if needed, else keep resized)
  - ImageNet normalization
  - NO random transforms (deterministic inference)
- [ ] Create `data/augmentation.py` with `get_train_transforms()` and `get_test_transforms()`
- [ ] Log augmentation config to results JSON for reproducibility
- [ ] Option: Validate augmentation on sample images (visual inspection, sanity check)

**Specifications:**
- **Framework:** torchvision.transforms (PyTorch) OR TensorFlow data augmentation
- **Input size:** Variable (100-3000 px) → output: 224×224
- **Determinism:** Use seed for any probabilistic operations during development
- **Intensity:** Moderate augmentation (avoid excessive distortion for crop disease recognition)

**Dependencies:** FEATURE 2.1, 2.2

**Effort:** Low (1-2 days)

---

#### **FEATURE 2.5: Sample Subset for Local Development**

**Description:** Create lightweight (~500 MB) sample dataset for CPU-only development and unit testing.

**User Story:**  
As a developer, I need a small, representative subset of both PlantVillage and PlantDoc that runs fast on my laptop (CPU only) so that I can test code without waiting for cloud GPU resources.

**Acceptance Criteria:**
- [ ] Extract 10 images per class from PlantVillage (10 × 37 = 370 images)
- [ ] Extract 5 images per class from PlantDoc (5 × 28 = 140 images)
- [ ] Maintain directory structure: `data/sample_subset/plantvillage/` and `data/sample_subset/plantdoc/`
- [ ] Mirror label organization (class folders with images)
- [ ] Total size: ~500 MB (verify with `du -sh`)
- [ ] Create reproducible script: `scripts/create_sample_subset.py --seed 42 --per_class 10`
- [ ] Commit sample subset to Git (enable CI/testing)
- [ ] Document in README: when to use sample vs full dataset

**Specifications:**
- **Sampling method:** Stratified random per class
- **Seed:** `42`
- **Size on disk:** Target ≤500 MB
- **.gitignore:** Exclude full datasets, include sample subset

**Dependencies:** FEATURE 2.1, 2.2

**Effort:** Low (1 day)

---

### **CATEGORY: Model Architecture (P0 - CRITICAL)**

#### **FEATURE 3.1: Teacher Model (ViT-Base)**

**Description:** Implement Vision Transformer (ViT-Base) as the teacher model for knowledge distillation.

**User Story:**  
As a researcher, I need a strong teacher model (ViT-Base) pre-trained on ImageNet that can learn rich representations of crop diseases so that the student model can distill this knowledge for edge deployment.

**Acceptance Criteria:**
- [ ] Load ViT-Base from `timm` library (recommended) or `transformers` (HuggingFace)
- [ ] Initialize with ImageNet pre-training weights
- [ ] Replace classification head: 1000 → 37 output classes (PlantVillage)
- [ ] Forward pass: (B, 3, 224, 224) → (B, 37)
- [ ] Implement freeze/unfreeze for transfer learning
- [ ] Log model config: num_parameters, FLOPs, model size (MB)
- [ ] Implement `models/teacher_vit.py` with:
  - `load_teacher_vit(num_classes=37, pretrained=True)` function
  - Forward hook for feature extraction (intermediate layer activations)
  - Parameter count logging

**Specifications:**
- **Architecture:** Vision Transformer Base (ViT-B/16) from TIMM
- **Input:** (B, 3, 224, 224)
- **Output:** (B, 37) class logits
- **Params:** ~86M
- **Model size (FP32):** ~340 MB
- **Pre-training:** ImageNet-1K
- **Initialization:** Fine-tuning (all params trainable, or frozen backbone + trainable head TBD)

**Dependencies:** None

**Effort:** Low (1 day, mostly using pre-built models)

---

#### **FEATURE 3.2: Student Model (MobileNetV3-Small)**

**Description:** Implement MobileNetV3-Small as the lightweight student model for edge deployment.

**User Story:**  
As a researcher, I need a lightweight student model (MobileNetV3-Small) that is efficient on edge devices while being distillable from the teacher so that we achieve edge deployment with minimal accuracy loss.

**Acceptance Criteria:**
- [ ] Load MobileNetV3-Small from `timm` or `torchvision`
- [ ] Initialize with ImageNet pre-training weights (optional, compare vs random init)
- [ ] Replace classification head: 1000 → 37 output classes
- [ ] Forward pass: (B, 3, 224, 224) → (B, 37)
- [ ] Log model specs:
  - Params: ~2.5M (target: <5M)
  - FLOPs: ~57M
  - FP32 model size: ~5.4 MB
  - INT8 quantized: ~1.5 MB
- [ ] Implement `models/student_mobilenet.py` with:
  - `load_student_mobilenet(num_classes=37, pretrained=True)` function
  - Hooks for intermediate layer activation (for KD)
  - Easy weight initialization (match teacher or random)

**Specifications:**
- **Architecture:** MobileNetV3-Small
- **Input:** (B, 3, 224, 224)
- **Output:** (B, 37)
- **Params:** ~2.5M
- **Model size (FP32):** ~5.4 MB
- **Model size (INT8):** ~1.5 MB ✅ (meets ≤10 MB requirement)
- **MACs:** ~57M (efficient inference)
- **Pre-training:** ImageNet-1K (option to test from scratch)

**Dependencies:** None

**Effort:** Low (1 day)

---

#### **FEATURE 3.3: Model Loading & Serialization**

**Description:** Implement robust model loading, saving, and format conversion utilities.

**User Story:**  
As a developer, I need reliable model serialization functions that work across PyTorch/TensorFlow, support checkpointing, and enable conversion to TensorFlow Lite so that models can be trained, evaluated, and deployed consistently.

**Acceptance Criteria:**
- [ ] Implement `models/model_utils.py` with functions:
  - `save_checkpoint(model, optimizer, epoch, loss, filepath)` → PyTorch .pt or .pth
  - `load_checkpoint(filepath, model, optimizer, device='cpu')` → restore state_dict
  - `load_model_inference(filepath, model_class, device='cpu')` → load for inference only
- [ ] Support map_location to handle GPU → CPU loading
- [ ] Add model metadata saving: architecture name, num_classes, input_size, training config
- [ ] Implement versioning: save git commit hash with model checkpoint
- [ ] Test load/save cycle: model → save → load → forward pass matches
- [ ] Document checkpoint format and naming convention

**Specifications:**
- **Checkpoint format:** PyTorch `.pt` (recommended) or TensorFlow `.h5`
- **Metadata:** Save alongside checkpoint as JSON (model config, training epoch, loss, accuracy)
- **Compatibility:** Handle device mismatches (GPU ↔ CPU)
- **Naming convention:** `checkpoint_epoch_{epoch}_acc_{acc:.4f}.pt`

**Dependencies:** FEATURE 3.1, 3.2

**Effort:** Low (1 day)

---

#### **FEATURE 3.4: Model Configuration & Factory**

**Description:** Implement centralized model instantiation and configuration management.

**User Story:**  
As a developer, I need a factory pattern for model instantiation that reads from a single config file so that I can easily switch between teacher/student, ViT/EfficientNet variants without code changes.

**Acceptance Criteria:**
- [ ] Create `config/model_config.yaml`:
  ```yaml
  models:
    teacher:
      name: "vit_base"
      num_classes: 37
      pretrained: true
      freeze_backbone: false
    student:
      name: "mobilenetv3_small"
      num_classes: 37
      pretrained: true
      freeze_backbone: false
  ```
- [ ] Implement `models/model_factory.py` with:
  - `get_teacher(config)` → ViT-Base instance
  - `get_student(config)` → MobileNetV3-Small instance
- [ ] Support swapping: `vit_base` ↔ `efficientnet_b3`, `mobilenetv3_small` ↔ `mobilenetv3_large`
- [ ] Validate config on load (raise error if invalid model name)
- [ ] Log instantiated model to console + results JSON

**Specifications:**
- **Config format:** YAML (human-readable, easy to update)
- **Supported models:** Teacher: {ViT-Base, EfficientNet-B3}, Student: {MobileNetV3-Small, MobileNetV3-Large}
- **Validation:** Check num_classes, pretrained availability

**Dependencies:** FEATURE 3.1, 3.2, 3.3

**Effort:** Low (1 day)

---

### **CATEGORY: Federated Learning Engine (P0 - CRITICAL)**

#### **FEATURE 4.1: Federated Server (FedAvg & FedProx Aggregation)**

**Description:** Implement the central federated learning server with FedAvg and FedProx aggregation algorithms.

**User Story:**  
As a researcher, I need a federated server that aggregates model updates from clients using FedAvg (vanilla) and FedProx (non-IID robust) so that I can compare their performance under non-IID data distributions.

**Acceptance Criteria:**
- [ ] Implement `core/federated_server.py` with:
  - `FederatedServer` class (abstract base)
  - `FedAvgServer(FederatedServer)` → vanilla averaging aggregation
  - `FedProxServer(FederatedServer)` → proximal term aggregation
- [ ] **FedAvg aggregation:**
  - Receive model updates from K clients
  - Compute weighted average: $w_{t+1} = \frac{1}{K} \sum_{k=1}^{K} w_k^{(t)}$
  - Return aggregated model to clients
- [ ] **FedProx aggregation:**
  - Proximal term: $w_{t+1} = w_t - \eta \cdot (\nabla f(w) + \mu (w - w_t))$
  - μ parameter (default: 0.01) to stabilize non-IID training
  - Adjust aggregation to include proximal penalty
- [ ] Initialize with T=100 rounds (locked)
- [ ] Client sampling: All 10 clients per round (no random sampling in v1)
- [ ] Logging:
  - Per-round: aggregated loss, aggregated accuracy, per-client accuracy
  - Save to `results/server_log.csv`
- [ ] Implement `select_clients(round)` → list of client IDs (all 10 in v1)
- [ ] Implement `aggregate(client_models, client_sizes)` → global model

**Specifications:**
- **Algorithm:** FedAvg (Mcmahan et al., 2017) + FedProx (Li et al., 2020)
- **Update rule:** Weighted averaging by data size per client
- **Rounds:** 100 (fixed)
- **Learning rate:** Global LR = 0.01 (client-side learning rate, server doesn't learn)
- **μ for FedProx:** 0.01 (default, ablate if time permits: 0.001, 0.01, 0.1)
- **Client sampling:** 10/10 (all selected per round)

**Dependencies:** None

**Effort:** Medium (3-4 days)

---

#### **FEATURE 4.2: Federated Client (Local Training)**

**Description:** Implement federated client with local SGD training, knowledge distillation, and model upload.

**User Story:**  
As a researcher, I need federated clients that perform local training with knowledge distillation, compute gradients, and upload models to the server so that I can simulate realistic privacy-preserving federated learning.

**Acceptance Criteria:**
- [ ] Implement `core/federated_client.py` with:
  - `FederatedClient` class
  - `__init__(client_id, dataset, model_student, model_teacher, config)`
  - `local_train(rounds)` → performs E local epochs with SGD
  - `get_model_update()` → returns model weights
  - `set_global_model(model)` → receives aggregated model from server
- [ ] **Local training loop:**
  - E = 5 local epochs (locked, can ablate 5 vs 10)
  - Batch size = 32 (locked)
  - Optimizer: SGD with momentum 0.9, LR = 0.01
  - Loss: CE + KD loss (see FEATURE 5.1)
- [ ] Track per-client metrics:
  - Local accuracy per epoch
  - Local loss per epoch
  - Upload model size (MB)
- [ ] Logging: Save client-level metrics to `results/client_logs/client_{id}.csv`
- [ ] Implement `compute_loss(outputs, targets, teacher_outputs)` → combined CE + KD

**Specifications:**
- **Local epochs:** 5 (locked)
- **Batch size:** 32
- **Optimizer:** SGD(lr=0.01, momentum=0.9)
- **Loss:** CE + KD (detailed in FEATURE 5.1)
- **Model upload:** Full model (no gradient compression in v1)
- **Update frequency:** After E local epochs

**Dependencies:** FEATURE 3.2 (student model), FEATURE 5.1 (KD loss)

**Effort:** Medium (3-4 days)

---

#### **FEATURE 4.3: Federated Training Loop (Multi-Round Orchestration)**

**Description:** Orchestrate the end-to-end federated learning loop: server initialization, client selection, local training, aggregation, convergence checking.

**User Story:**  
As a researcher, I need a high-level orchestration script that runs the full federated learning pipeline (100 rounds) with server/client coordination so that I can train a model end-to-end without manual round-by-round management.

**Acceptance Criteria:**
- [ ] Implement `core/federated_training.py` with:
  - `FederatedTrainer` class (orchestrates all components)
  - `run(num_rounds=100)` → main training loop
  - `validate_on_target_domain()` → evaluate global model on PlantDoc val set every K rounds
- [ ] **Per-round workflow:**
  1. Server selects clients (all 10)
  2. Each client receives global model
  3. Each client trains for E local epochs
  4. Each client uploads model to server
  5. Server aggregates updates (FedAvg or FedProx)
  6. Evaluate global model on PlantDoc val set (every 5 rounds)
  7. Save checkpoint if val accuracy improves
- [ ] **Convergence criteria:**
  - Fixed 100 rounds (no early stopping in v1)
  - Log: round number, global loss, global accuracy (aggregated), per-client accuracy
- [ ] Implement checkpointing:
  - Save best model (based on target-domain accuracy)
  - Save latest model every 10 rounds
- [ ] Logging:
  - `results/federated_log.csv`: round, global_loss, global_acc, target_domain_acc
  - Save after each round (enable monitoring/debugging)

**Specifications:**
- **Rounds:** 100 (locked)
- **Validation frequency:** Every 5 rounds
- **Convergence:** 100 fixed rounds, no early stopping in v1
- **Checkpoint strategy:** Save best on target domain + latest
- **Logging:** Per-round, human-readable CSV

**Dependencies:** FEATURE 4.1, 4.2

**Effort:** Medium (2-3 days)

---

#### **FEATURE 4.4: Non-IID Data Distribution Simulation**

**Description:** Implement Dirichlet-based non-IID client data distribution for realistic FL evaluation.

**User Story:**  
As a researcher, I need to simulate realistic non-IID data distributions (some clients have fewer disease types) using Dirichlet sampling so that I can evaluate FL robustness on heterogeneous client datasets.

**Acceptance Criteria:**
- [ ] Implement `core/non_iid_sampler.py` with:
  - `DirichletNonIIDSampler` class
  - `sample_clients(dataset, num_clients, alpha)` → returns per-client image indices
- [ ] **Dirichlet(α=0.1) sampling:**
  - For each client k, sample per-class probability: p_k ~ Dirichlet(α * [1, ..., 1] for each class)
  - Sample images per client: multinomial using p_k
  - Result: Some clients get ~200 images of 5 classes, others get ~300 images of 20 classes
- [ ] **IID baseline (sanity check):**
  - Uniform class distribution per client
  - Each client: ~270 images with balanced class representation
- [ ] Log per-client statistics:
  - Images per client: min/max/mean/std
  - Classes per client: min/max/mean
  - Save to `data/client_distributions.json` with per-client class counts
- [ ] Reproducibility: Fixed seed (42) for exact same splits across runs

**Specifications:**
- **Alpha (non-IID):** 0.1 (strong non-IID, standard)
- **Alpha (IID baseline):** Use uniform distribution (alpha → ∞ limit)
- **Num clients:** 10
- **Total images:** 2,670 (PlantDoc train)
- **Per-client avg:** 267 images (varies by Dirichlet draw)
- **Seed:** 42

**Dependencies:** FEATURE 2.2, 2.3

**Effort:** Low-Medium (1-2 days)

---

#### **FEATURE 4.5: Client-Server Communication Tracking**

**Description:** Implement detailed logging of communication costs (bandwidth, rounds, per-client upload size).

**User Story:**  
As a researcher, I need to track and report communication overhead (MB per round, total MB, estimated transfer time) so that I can analyze scalability and justify the communication budget in the paper.

**Acceptance Criteria:**
- [ ] Track per-round metrics:
  - Model upload size per client (MB)
  - Aggregated upload total (MB)
  - Estimated transfer time at 2 Mbps (LTE rural)
- [ ] Compute aggregated statistics:
  - Total MB per client over 100 rounds
  - Total MB per round (sum of all clients)
  - Time-to-complete at various bandwidths (0.5, 1, 2, 5 Mbps)
- [ ] Implement in `core/communication_tracker.py`:
  - `log_round_communication(round, client_uploads, model_size)` → logs metrics
  - `compute_communication_stats()` → summary statistics
- [ ] Save to `results/communication_log.csv`:
  - Round, num_clients, upload_size_mb, total_mb_per_round, estimated_time_2mbps
- [ ] Validation: MobileNetV3-Small FP32 = 5.4 MB → 10 clients × 5.4 = 54 MB/round expected
- [ ] Final report in results: total comm budget, time estimates, analysis

**Specifications:**
- **Model size:** ~5.4 MB (MobileNetV3-Small FP32)
- **Per-round:** 54 MB (10 clients × 5.4 MB)
- **Total (100 rounds):** 5,400 MB = ~540 MB per client
- **Bandwidth scenarios:** 0.5 Mbps (slow rural), 1 Mbps (typical rural), 2 Mbps (good rural LTE)
- **Time estimate:** 100 rounds × 54 MB ÷ 2 Mbps ÷ 8 (bits/byte) ≈ 1 hour per round-trip

**Dependencies:** FEATURE 4.2, 4.3

**Effort:** Low (1 day)

---

#### **FEATURE 4.6: Federated Experiment Manager**

**Description:** Implement experiment manager to run multiple FL configurations (FedAvg IID, FedAvg non-IID, FedProx non-IID, etc.).

**User Story:**  
As a researcher, I need an experiment manager that can run multiple federated learning configurations (different algorithms, IID/non-IID splits, with/without KD) and track results so that I can systematically evaluate and compare all baselines.

**Acceptance Criteria:**
- [ ] Implement `experiments/experiment_manager.py` with:
  - `ExperimentConfig` dataclass: algorithm, iid_mode, use_kd, seed, num_rounds, etc.
  - `ExperimentRunner` class: orchestrates full experiment from data loading → training → evaluation
  - `run_experiment(config)` → single experiment
  - `run_batch(config_list)` → run multiple experiments sequentially
- [ ] **Experiment variations (minimum set):**
  1. FedAvg IID (no KD) — baseline sanity check
  2. FedAvg Non-IID (no KD) — FL robustness test
  3. FedProx Non-IID (no KD) — proximal term benefit
  4. FedAvg IID + KD — KD on IID
  5. FedAvg Non-IID + KD — KD on non-IID
  6. FedProx Non-IID + KD — full method
- [ ] For each experiment, log:
  - Config (algorithm, IID, KD settings, hyperparams)
  - Per-round metrics: loss, accuracy, target-domain accuracy
  - Final metrics: source F1, target F1, domain gap
  - Checkpoints: best model, latest model
  - Metadata: seed, duration, hardware (GPU?)
- [ ] Save to `results/{exp_name}/` directory structure:
  - `config.json` — experiment config
  - `federated_log.csv` — per-round metrics
  - `final_metrics.json` — source/target F1, domain gap, comm costs
  - `model_best.pt` — best model checkpoint

**Specifications:**
- **Experiment configs:** Stored in `experiments/configs/` (YAML or JSON)
- **Results organization:** One directory per experiment with timestamped runs
- **Tracking:** Git commit hash, date, duration, hardware specs logged
- **Reproducibility:** All seeds, configs, data splits saved with results

**Dependencies:** FEATURE 4.1-4.5, FEATURE 5.1

**Effort:** Medium (2-3 days)

---

### **CATEGORY: Knowledge Distillation (P0 - CRITICAL)**

#### **FEATURE 5.1: Standard Knowledge Distillation Loss**

**Description:** Implement standard KD loss combining cross-entropy and KL divergence of soft targets.

**User Story:**  
As a researcher, I need a knowledge distillation loss that combines soft targets from the teacher with hard labels so that the student learns robust features from the teacher while remaining trained on true labels.

**Acceptance Criteria:**
- [ ] Implement `core/distillation_loss.py` with:
  - `KnowledgeDistillationLoss` class
  - `forward(student_logits, targets, teacher_logits, temperature=4, alpha=0.5)` → scalar loss
- [ ] **Loss formula:**
  $$\mathcal{L} = \alpha \cdot \mathcal{L}_{CE}(y, \sigma(z_s)) + (1-\alpha) \cdot T^2 \cdot \mathrm{KL}(\sigma(z_t/T) \| \sigma(z_s/T))$$
  where:
  - $z_s$ = student logits, $z_t$ = teacher logits
  - $\sigma$ = softmax, $T$ = temperature
  - α = mixing weight (default 0.5)
  - T = temperature (default 4)
- [ ] Implement components:
  - `CrossEntropyLoss(student_logits, hard_targets)` 
  - `KL_divergence(teacher_soft, student_soft)` with temperature scaling
- [ ] Make hyperparams configurable: temperature (T), alpha (α)
- [ ] Support batched computation: (B, C) inputs
- [ ] Validation: Test loss computation on random tensors

**Specifications:**
- **Temperature T:** Default 4 (ablate: 2, 4, 8, 16 if time permits)
- **Alpha α:** Default 0.5 (ablate: 0.3, 0.5, 0.7)
- **CE weight:** α (hard label importance)
- **KD weight:** (1-α) (soft target importance)
- **Backward compatibility:** Disable KD (α=1.0) = pure CE loss

**Dependencies:** None

**Effort:** Low (1 day)

---

#### **FEATURE 5.2: Adaptive Knowledge Distillation (Optional Ablation)**

**Description:** Implement adaptive KD with entropy-based weighting to handle uncertain teacher predictions.

**User Story:**  
As a researcher, I need an adaptive KD loss that down-weights KD on samples where the teacher is uncertain (high entropy) so that the student doesn't over-fit to noisy teacher predictions under non-IID data.

**Acceptance Criteria:**
- [ ] Implement `core/adaptive_kd_loss.py` with:
  - `AdaptiveKDLoss` class extending `KnowledgeDistillationLoss`
  - `forward(student_logits, targets, teacher_logits, temperature=4, alpha=0.5)` → scalar loss
- [ ] **Adaptive weighting formula:**
  $$\lambda(x) = 1 - H(\sigma(z_t)) / \log(C)$$
  where:
  - $H$ = Shannon entropy of teacher softmax
  - $C$ = number of classes (37)
  - High entropy (uncertain) → $\lambda$ close to 0 (low KD weight)
  - Low entropy (confident) → $\lambda$ close to 1 (high KD weight)
- [ ] **Adaptive loss:**
  $$\mathcal{L}_{\text{adaptive}} = \alpha \cdot \mathcal{L}_{CE} + (1-\alpha) \cdot \lambda(x) \cdot T^2 \cdot \mathrm{KL}$$
- [ ] Logging: Save per-sample $\lambda$ values to understand which samples have high/low weights
- [ ] **Status:** OPTIONAL ablation (on/off comparison), not required for v1

**Specifications:**
- **Entropy normalization:** log(C) = log(37) ≈ 3.61
- **Weighting range:** λ ∈ [0, 1]
- **Rationale:** Prevent KD from hurting on uncertain/noisy samples in non-IID settings
- **Ablation:** Run FedProx+KD vs FedProx+AdaptiveKD, compare target F1 (expect improvement ~0-1 pp)

**Dependencies:** FEATURE 5.1

**Effort:** Low (1-2 days)

**Priority:** P2 (optional, only if time permits after core features)

---

#### **FEATURE 5.3: Teacher-Student Forward Pass Integration**

**Description:** Integrate teacher and student forward passes in training loop for synchronized KD.

**User Story:**  
As a developer, I need to cleanly integrate teacher and student forward passes so that both models process the same batch and generate logits for KD loss computation.

**Acceptance Criteria:**
- [ ] Implement in `core/federated_client.py`:
  - `forward_with_kd(batch, student_model, teacher_model)` → (student_loss, kd_loss)
  - Ensure both models see same input
  - Teacher: no_grad() context (inference only, no backprop through teacher)
  - Student: compute gradients
- [ ] Support teacher model on CPU/GPU device (may differ from student)
- [ ] Handle batch processing:
  - Input: (B, 3, 224, 224)
  - Student output: (B, 37) logits
  - Teacher output: (B, 37) logits
- [ ] Combine losses: total_loss = ce_loss + kd_weight * kd_loss
- [ ] Backward pass: backprop through student only
- [ ] Validation: Verify student gradients are non-zero, teacher gradients are zero

**Specifications:**
- **Teacher inference:** `with torch.no_grad(): teacher_logits = teacher_model(batch)`
- **Student forward:** `student_logits = student_model(batch)` (requires grad)
- **Loss combination:** Configurable via `distillation_weight` parameter
- **Device handling:** Flexible (both CPU, both GPU, or mixed)

**Dependencies:** FEATURE 3.1, 3.2, 5.1

**Effort:** Low (1 day)

---

### **CATEGORY: Edge Optimization (P1 - CORE)**

#### **FEATURE 6.1: Post-Training Quantization (PTQ INT8)**

**Description:** Implement INT8 quantization to compress the student model for edge deployment.

**User Story:**  
As a researcher, I need to quantize the student model (FP32 → INT8) so that the model size reduces from 5.4 MB to ~1.5 MB while maintaining accuracy for efficient edge deployment.

**Acceptance Criteria:**
- [ ] Implement `optimization/quantizer.py` with:
  - `quantize_to_int8(model, calibration_dataset, output_path)` → quantized model
- [ ] **Quantization method:** Post-Training Quantization (PTQ)
  - Load trained FP32 model
  - Calibrate on 500 random images from PlantVillage (representative subset)
  - Quantize weights and activations to INT8
- [ ] **Calibration procedure:**
  - Use representative calibration dataset (~500 images)
  - Compute activation ranges (min/max) for each layer
  - Compute weight quantization scales
- [ ] **Output formats:**
  - FP32 baseline: `model_student_fp32.pt` (~5.4 MB)
  - INT8 quantized: `model_student_int8.tflite` (~1.5 MB)
- [ ] **Validation:**
  - Compare FP32 vs INT8 accuracy on validation set
  - Report: accuracy drop, size reduction (MB), latency improvement (ms)
  - Target: ≤2 pp accuracy drop, 3x size reduction
- [ ] Logging: Save quantization report `results/quantization_report.json`

**Specifications:**
- **Quantization type:** Symmetric INT8 (simpler than asymmetric)
- **Calibration size:** 500 random images
- **Calibration method:** Min-max statistics per layer
- **Output model size (INT8):** Target ≤1.5 MB ✅
- **Framework:** PyTorch → ONNX → TensorFlow Lite (or TF native quantization)

**Dependencies:** FEATURE 3.2, 6.2

**Effort:** Medium (2-3 days)

---

#### **FEATURE 6.2: Model Export to TensorFlow Lite**

**Description:** Export quantized student model to TensorFlow Lite format (.tflite) for mobile deployment.

**User Story:**  
As a researcher, I need to export the student model to TensorFlow Lite so that I can deploy it on Samsung Galaxy A31 and benchmark edge latency/memory.

**Acceptance Criteria:**
- [ ] Implement `deployment/export_tflite.py` with:
  - `export_to_tflite(pytorch_model, input_shape, output_path)` → .tflite file
  - Support both FP32 and INT8 export
- [ ] **Export pipeline:**
  1. Load trained PyTorch model
  2. Convert PyTorch → ONNX (intermediate format)
  3. Convert ONNX → TensorFlow graph
  4. Quantize if needed (INT8)
  5. Convert TensorFlow → TensorFlow Lite
- [ ] **Input/output specs:**
  - Input: (1, 224, 224, 3) — batch=1, RGB
  - Output: (1, 37) — logits
- [ ] **Validation:**
  - Load exported .tflite model
  - Run inference on test batch
  - Compare outputs with PyTorch (small numerical differences OK)
- [ ] **Output files:**
  - `model_student_fp32.tflite` (~5.4 MB)
  - `model_student_int8.tflite` (~1.5 MB)
- [ ] Documentation: Save input/output shapes, preprocessing steps to `results/model_metadata.json`

**Specifications:**
- **Export format:** TensorFlow Lite (.tflite)
- **Framework chain:** PyTorch → ONNX → TensorFlow → TFLite
- **Input shape:** (1, 224, 224, 3)
- **Output shape:** (1, 37)
- **Quantization options:** FP32, INT8
- **Compatibility:** Android, iOS, embedded Linux

**Dependencies:** FEATURE 3.2, 6.1

**Effort:** Medium (2-3 days)

---

#### **FEATURE 6.3: Structured Pruning (Optional Ablation)**

**Description:** Implement optional channel-level pruning to further compress the model (if time permits).

**User Story:**  
As a researcher, I may need to apply channel pruning to further reduce model size and latency if the INT8 quantization alone doesn't meet latency targets on edge devices.

**Acceptance Criteria:**
- [ ] Implement `optimization/pruning.py` (OPTIONAL, P2 priority):
  - `prune_channels(model, sparsity_target=0.3)` → pruned model
  - Identify low-magnitude filters/channels
  - Remove channels with small L2 norms
  - Fine-tune pruned model on validation data
- [ ] **Metrics:**
  - Sparsity target: 30-50% (remove 30-50% of channels)
  - Accuracy drop: target ≤1 pp
  - Latency improvement: expected ~20-30% faster
- [ ] **Status:** OPTIONAL ablation (only if time permits)

**Specifications:**
- **Pruning method:** L1/L2 magnitude-based channel pruning
- **Sparsity targets:** 0.2, 0.3, 0.5 (ablate)
- **Fine-tuning:** 5-10 epochs on validation data to recover accuracy
- **Deployment:** Export pruned model to TFLite

**Dependencies:** FEATURE 6.1, 6.2

**Effort:** Medium (2-3 days)

**Priority:** P2 (optional, only if INT8 alone doesn't meet targets)

---

### **CATEGORY: Evaluation & Metrics (P1 - CORE)**

#### **FEATURE 7.1: Cross-Domain Evaluation (Source vs Target)**

**Description:** Implement evaluation on both source (PlantVillage) and target (PlantDoc) domains to measure domain-shift impact.

**User Story:**  
As a researcher, I need to evaluate every trained model on both PlantVillage (source) and PlantDoc (target) to measure domain gap and justify knowledge distillation's benefit.

**Acceptance Criteria:**
- [ ] Implement `evaluation/cross_domain_eval.py` with:
  - `evaluate_model(model, source_loader, target_loader, device)` → source_metrics, target_metrics
- [ ] **Metrics per domain:**
  - Top-1 accuracy
  - Macro-F1 (recommended for class imbalance)
  - Per-class F1 (identify which crops suffer most)
- [ ] **For each method, report:**
  - Source accuracy (PlantVillage val) — upper bound
  - Target accuracy (PlantDoc test) — true performance
  - Domain gap Δ = Source Acc - Target Acc (expected ~15-25 pp)
- [ ] Logging: Save per-class F1 to `results/per_class_f1.csv`:
  - Model, source_f1, target_f1, domain_gap, crop_type
- [ ] Create visualization: Domain gap histogram per crop (which crops hardest?)
- [ ] Validation: Verify source acc ≥ target acc (expected due to domain shift)

**Specifications:**
- **Source set:** PlantVillage test split (9,479 images)
- **Target set:** PlantDoc test split (252 images)
- **Metrics:** Accuracy, macro-F1 (primary), per-class F1
- **Reporting:** Average + std (use stratified k-fold if needed given small target set)
- **Logging:** CSV with all metrics, save confidence intervals

**Dependencies:** FEATURE 2.1, 2.2, 2.3

**Effort:** Low (1-2 days)

---

#### **FEATURE 7.2: Per-Client Performance Tracking**

**Description:** Track and report per-client accuracy throughout federated training to detect data quality issues.

**User Story:**  
As a researcher, I need to monitor individual client accuracy per round to identify problematic clients (low quality data, poor training) and validate that federated learning benefits all clients.

**Acceptance Criteria:**
- [ ] Implement in `core/federated_client.py`:
  - After each local training epoch, evaluate client model on local test set
  - Log: client_id, round, local_accuracy, local_loss
- [ ] **Tracking:**
  - Evaluate client model on ~50 held-out test images per client (from their local data)
  - Save to `results/client_accuracy_log.csv`
  - Columns: round, client_id, local_train_acc, local_test_acc, local_loss
- [ ] **Aggregation:**
  - Per-round: compute mean/std of per-client accuracy
  - Log aggregated stats to `results/federated_log.csv`
- [ ] **Analysis:**
  - Identify which clients improve fastest/slowest
  - Check if any client plateaus early (data quality issue?)
  - Verify convergence is synchronized across clients
- [ ] Visualization: Line plot (round vs accuracy) per client + mean ± std

**Specifications:**
- **Per-client test set:** ~50 images held out during local training
- **Evaluation frequency:** After each local epoch (or every round)
- **Logging:** CSV with per-client accuracy and loss
- **Aggregation:** Mean/std/min/max per round

**Dependencies:** FEATURE 4.2

**Effort:** Low (1 day)

---

#### **FEATURE 7.3: Baseline Methods (Centralized, Local-Only)**

**Description:** Implement centralized training and local-only training baselines for comparison.

**User Story:**  
As a researcher, I need to train baseline models (centralized on source, local on target) to establish upper/lower bounds so that I can contextualize federated learning's performance.

**Acceptance Criteria:**
- [ ] **Centralized baseline (upper bound):**
  - Train single model on full PlantVillage (47,394 images)
  - Use same architecture (ViT-Base teacher, MobileNetV3-Small student) + KD
  - Train for equivalent number of epochs as FL (100 rounds × 5 epochs = 500 epochs)
  - Evaluate on PlantDoc test (target domain)
  - Expected: highest accuracy (full data, no non-IID effect)
- [ ] **Local-only baseline (lower bound):**
  - Train separate models on each client's PlantDoc data only (no collaboration)
  - Average their PlantDoc accuracies
  - Expected: lower accuracy (limited data, no knowledge sharing)
- [ ] **Centralized + KD ablation:**
  - Same as centralized, but with/without KD
  - Compare: centralized (no KD) vs centralized (+ KD)
- [ ] Save baseline models and results to `results/baselines/`
- [ ] Report in final table: upper/lower bounds for context

**Specifications:**
- **Centralized:**
  - Model: MobileNetV3-Small (same as federated student)
  - Training: SGD, lr=0.01, momentum=0.9
  - Epochs: 500 (equivalent to 100 FL rounds × 5 local epochs)
  - Evaluation: PlantDoc test set
- **Local-only:**
  - Model: MobileNetV3-Small per client
  - Training: On PlantDoc train subset only
  - Average accuracy across clients
- **Duration:** Track training time to compare efficiency

**Dependencies:** FEATURE 3.2, 5.1

**Effort:** Medium (2-3 days, mostly training time on cloud)

---

#### **FEATURE 7.4: Confusion Matrix & Per-Class Analysis**

**Description:** Generate confusion matrices and per-class analysis to identify which crop types suffer most from domain shift.

**User Story:**  
As a researcher, I need detailed per-class performance (confusion matrices, per-class F1, false positive rates) so that I can identify which crops/diseases are hardest to recognize under domain shift.

**Acceptance Criteria:**
- [ ] Implement `evaluation/detailed_analysis.py` with:
  - `compute_confusion_matrix(predictions, targets, num_classes)` → (C, C) matrix
  - `compute_per_class_metrics(confusion_matrix)` → per-class F1, precision, recall
- [ ] **Outputs:**
  - Confusion matrix as heatmap (saved as PNG)
  - Per-class F1 table (CSV): class_name, f1_source, f1_target, delta
  - Per-crop summary (average F1 across diseases for each crop)
- [ ] **Analysis:**
  - Identify most-confused class pairs
  - Identify crops with largest domain gap
  - Identify crops where KD helps most
- [ ] Logging: Save to `results/detailed_analysis/`
  - `confusion_matrix_{method}.png` — heatmap
  - `per_class_metrics_{method}.csv` — detailed table
  - `crop_summary_{method}.json` — aggregate per crop

**Specifications:**
- **Confusion matrix:** (37, 37) for all classes
- **Visualization:** Seaborn/matplotlib heatmap
- **Metrics:** Precision, recall, F1 per class
- **Comparison:** Per-method (centralized, fedavg, fedprox, etc.)

**Dependencies:** FEATURE 7.1

**Effort:** Low (1-2 days)

---

#### **FEATURE 7.5: Statistical Significance Testing**

**Description:** Implement statistical testing to verify that observed improvements are significant.

**User Story:**  
As a researcher, I need statistical significance tests (confidence intervals, hypothesis tests) to validate that +1.5 pp improvements in target F1 are real, not noise.

**Acceptance Criteria:**
- [ ] Implement `evaluation/statistical_tests.py` with:
  - `compute_confidence_intervals(predictions, targets, ci=0.95)` → mean ± std
  - `paired_t_test(method_a_preds, method_b_preds, targets)` → t-stat, p-value
  - `mcnemar_test(method_a_preds, method_b_preds, targets)` → McNemar test
- [ ] **Procedure:**
  - For each method, compute macro-F1 on target domain
  - Report: mean ± 95% CI
  - Pairwise comparisons: FedProx+KD vs FedAvg (test if +1.5 pp is significant)
  - Use appropriate test: paired t-test (if normal) or McNemar (categorical)
- [ ] **Results saved to:**
  - `results/significance_tests.json` — t-stats, p-values, CIs
  - `results/significance_summary.csv` — pairwise comparisons
- [ ] **Reporting in paper:**
  - Report: "FedProx+KD: 78.5 ± 2.1% (95% CI), significant vs FedAvg (p=0.03)"

**Specifications:**
- **Confidence level:** 95%
- **Tests:** Paired t-test (primary), McNemar test (secondary)
- **Assumptions:** Check normality (Shapiro-Wilk) to choose appropriate test
- **Multiple comparisons:** Apply Bonferroni correction if many pairwise tests

**Dependencies:** FEATURE 7.1

**Effort:** Low (1 day)

---

### **CATEGORY: Reproducibility & Configuration (P2 - POLISH)**

#### **FEATURE 8.1: Unified Configuration Management**

**Description:** Implement single YAML configuration file for all hyperparameters and paths (no hardcoding).

**User Story:**  
As a developer, I need a single config file that specifies all hyperparameters, paths, and settings so that I can run experiments across local/cloud environments without code changes.

**Acceptance Criteria:**
- [ ] Create `config/config.yaml` with sections:
  ```yaml
  environment:
    is_cloud: false  # Set to true on Kaggle/Colab
    device: "cuda"   # or "cpu"
    num_workers: 4
  
  data:
    local_sample_path: "./data/sample_subset"
    kaggle_plantvillage_path: "/kaggle/input/plantvillage-dataset"
    kaggle_plantdoc_path: "/kaggle/input/plantdoc-dataset"
    train_split: 0.6
    val_split: 0.2
    test_split: 0.2
    seed: 42
    augmentation:
      train: [flip, color_jitter, blur, rotate]
      test: [center_crop]
      input_size: [224, 224]
  
  models:
    teacher:
      name: "vit_base"
      num_classes: 37
      pretrained: true
    student:
      name: "mobilenetv3_small"
      num_classes: 37
      pretrained: true
  
  federated_learning:
    algorithm: "fedprox"  # or "fedavg"
    num_clients: 10
    num_rounds: 100
    local_epochs: 5
    batch_size: 32
    learning_rate: 0.01
    momentum: 0.9
    non_iid_alpha: 0.1  # Dirichlet alpha
  
  knowledge_distillation:
    enabled: true
    temperature: 4
    alpha: 0.5
    adaptive: false
  
  edge_deployment:
    quantize: true
    quantization_type: "int8"
    export_formats: ["tflite"]
  ```
- [ ] Implement `config/config_loader.py`:
  - `load_config(config_path)` → dict
  - Validate all required keys exist
  - Type-check values
  - Print config on startup (reproducibility)
- [ ] All code reads from this config (no hardcoded values)
- [ ] Config saved with results: `results/{exp_name}/config_used.yaml`

**Specifications:**
- **Format:** YAML (human-readable, easy to modify)
- **Validation:** Check all keys/values on load
- **Defaults:** Provide sensible defaults, document all TBDs
- **Version control:** Save config with every experiment

**Dependencies:** None

**Effort:** Low (1 day)

---

#### **FEATURE 8.2: Reproducibility Logging (Seeds, Versions, Hardware)**

**Description:** Log all reproducibility-critical information (random seeds, software versions, hardware specs) with every run.

**User Story:**  
As a researcher, I need comprehensive reproducibility logging so that anyone can reproduce my results years later by knowing exact seeds, versions, and hardware used.

**Acceptance Criteria:**
- [ ] Implement `utils/reproducibility.py` with:
  - `set_seeds(seed)` → set numpy, torch, random seeds
  - `log_environment()` → capture hardware, software versions
  - `log_run_metadata(config, experiment_name)` → save to JSON
- [ ] **Log file: `results/{exp_name}/metadata.json`**
  ```json
  {
    "experiment_name": "fedprox_non_iid_kd",
    "timestamp": "2026-05-01T14:32:00",
    "git_commit": "abc123def456...",
    "random_seeds": {
      "numpy": 42,
      "torch": 42,
      "random": 42,
      "dirichlet": 42
    },
    "hardware": {
      "device": "cuda",
      "cuda_version": "11.8",
      "gpu_model": "Tesla T4",
      "num_gpus": 1,
      "cpu_cores": 4
    },
    "software": {
      "python": "3.10.2",
      "torch": "2.0.1",
      "torchvision": "0.15.2",
      "tensorflow": "2.12.0"
    },
    "config_hash": "sha256:abc123...",
    "data_versions": {
      "plantvillage_kaggle_id": "deeppisal/plantvillage-dataset",
      "plantdoc_kaggle_id": "emmarex/plantdoc-dataset"
    },
    "duration_seconds": 3600,
    "status": "completed"
  }
  ```
- [ ] Save metadata before and after training
- [ ] Git integration: capture commit hash, check for uncommitted changes
- [ ] Hardware detection: GPU model, CUDA version, CPU count
- [ ] Duration tracking: wall-clock time from start to end

**Specifications:**
- **Random seed:** 42 (locked for v1)
- **Git info:** Commit hash, uncommitted changes check
- **Hardware:** GPU model, CUDA version, CPU cores, RAM
- **Software:** Python, PyTorch, TensorFlow versions
- **Data versions:** Kaggle dataset IDs/versions
- **Save location:** With every experiment's results

**Dependencies:** FEATURE 8.1

**Effort:** Low (1 day)

---

#### **FEATURE 8.3: Results Organization & Logging Convention**

**Description:** Define directory structure and file naming convention for all results to enable easy comparison and reproducibility.

**User Story:**  
As a researcher, I need a consistent results directory structure and file naming convention so that I can easily find and compare results across experiments.

**Acceptance Criteria:**
- [ ] Define results directory structure:
  ```
  results/
  ├── {experiment_name}_{timestamp}/
  │   ├── config_used.yaml
  │   ├── metadata.json
  │   ├── federated_log.csv           # Per-round: loss, acc, target_acc
  │   ├── final_metrics.json          # Source F1, target F1, domain gap, comm
  │   ├── client_accuracy_log.csv     # Per-client accuracy per round
  │   ├── communication_log.csv       # MB per round, bandwidth estimates
  │   ├── confusion_matrix.png        # Heatmap
  │   ├── per_class_f1.csv            # Per-class metrics
  │   ├── model_best.pt               # Best model checkpoint
  │   ├── model_latest.pt             # Latest model checkpoint
  │   └── visualizations/
  │       ├── convergence_curve.png
  │       ├── domain_gap_by_crop.png
  │       └── client_accuracy_timeline.png
  ```
- [ ] Naming convention:
  - Experiment: `{algorithm}_{iid_mode}_{kd_status}_{timestamp}`
  - Example: `fedprox_non_iid_kd_2026-05-01_14-32-15`
- [ ] Implement `utils/results_manager.py`:
  - `create_results_dir(experiment_name)` → returns results path
  - `save_metric(experiment_path, metric_name, value)` → append to CSV
  - `save_model(experiment_path, model, name)` → save checkpoint
  - `load_experiment(experiment_path)` → reload all results
- [ ] Implement `scripts/results_summary.py`:
  - Load all experiments from `results/`
  - Generate summary table: method, source F1, target F1, model size, latency
  - Generate LaTeX table for paper

**Specifications:**
- **Results root:** `./results/`
- **Per-experiment:** Timestamped subdirectory
- **Naming:** Snake case, descriptive
- **Format:** CSV for tabular data, JSON for hierarchical, PNG for figures, PT for models
- **Summary table:** CSV + LaTeX export

**Dependencies:** FEATURE 8.1, 8.2

**Effort:** Low (1-2 days)

---

#### **FEATURE 8.4: Experiment Tracking (Optional: Weights & Biases Integration)**

**Description:** Integrate Weights & Biases (W&B) for cloud experiment tracking, visualization, and comparison.

**User Story:**  
As a researcher, I need cloud-based experiment tracking so that I can monitor training in real-time, compare experiments easily, and share results with collaborators.

**Acceptance Criteria:**
- [ ] Integrate Weights & Biases (optional, can be skipped for v1):
  - Log config, metrics, artifacts to W&B
  - Create custom dashboard for federated learning metrics
  - Enable easy comparison of FedAvg vs FedProx vs baselines
- [ ] **Optional status:** Can skip in v1, implement in v2 if needed
- [ ] Fallback: Use local CSV logging (already covered in FEATURE 8.3)

**Specifications:**
- **Tool:** Weights & Biases (wandb)
- **Metrics logged:** Round, global_loss, global_acc, target_acc, per-client_acc
- **Artifacts:** Model checkpoints, config files
- **Status:** OPTIONAL (P2 priority)

**Dependencies:** FEATURE 8.1, 8.3

**Effort:** Low (1 day if implemented)

**Priority:** P2 (optional)

---

### **CATEGORY: Deployment & Benchmarking (P2 - POLISH)**

#### **FEATURE 9.1: Edge Device Benchmarking (Samsung Galaxy A31)**

**Description:** Benchmark the quantized student model on Samsung Galaxy A31 for latency and memory metrics.

**User Story:**  
As a researcher, I need to measure real on-device latency and memory consumption on Samsung Galaxy A31 so that I can validate the edge deployment claim and report accurate performance metrics.

**Acceptance Criteria:**
- [ ] Setup benchmarking environment:
  - Export INT8 model to TFLite format (FEATURE 6.2)
  - Install TensorFlow Lite benchmark tool on Galaxy A31 via ADB
  - Connect device via USB with ADB enabled
- [ ] **Benchmark procedure:**
  - Input: 224×224 RGB JPEG images (batch=1)
  - Run: 100+ inferences with TensorFlow Lite benchmark_model tool
  - Measure: latency (ms), peak memory (MB), throughput (FPS)
- [ ] **Device specs (log to results):**
  - Model: Samsung Galaxy A31
  - OS: Android version (e.g., 12)
  - SoC: MediaTek Helio G35 (or actual chipset)
  - RAM: 4-6 GB
  - TensorFlow Lite version
  - Number of threads used (typically 1-4)
- [ ] **Metrics to report:**
  - Median latency: target ≤ 250 ms ✅
  - P95 latency (95th percentile)
  - Peak memory: target ≤ 100 MB
  - Throughput: images per second
- [ ] Save benchmark results to `results/device_benchmarks.json`
- [ ] Compare FP32 vs INT8 models

**Specifications:**
- **Device:** Samsung Galaxy A31
- **Model format:** TensorFlow Lite (.tflite)
- **Benchmark tool:** TFLite benchmark_model (built-in)
- **Input:** (1, 224, 224, 3) uint8 quantized or float32
- **Runs:** 100+ iterations (warmup + measurement)
- **Metrics:** Latency (ms), memory (MB), FPS
- **Target:** ≤250 ms median latency

**Dependencies:** FEATURE 6.1, 6.2

**Effort:** Medium (2-3 days, including ADB setup)

---

#### **FEATURE 9.2: CPU Baseline Benchmarking (Fallback)**

**Description:** Provide CPU-only benchmarking as fallback if real device is unavailable.

**User Story:**  
As a researcher, I need a CPU benchmark fallback (laptop/server) in case I cannot access Samsung Galaxy A31 so that I can still report latency metrics and validate the edge deployment feasibility.

**Acceptance Criteria:**
- [ ] Implement CPU benchmarking in `deployment/edge_benchmarking.py`:
  - `benchmark_cpu(model_path, num_runs=100)` → latency, memory
- [ ] **CPU benchmark procedure:**
  - Load TFLite model on CPU (torch or TensorFlow CPU backend)
  - Generate random batches (1, 224, 224, 3)
  - Measure inference time: `time.perf_counter()`
  - Repeat 100+ times
  - Compute: mean, median, P95 latencies
- [ ] **Device specs (log):**
  - Processor: [CPU model, e.g., Ryzen 5500U]
  - Cores: [number of cores]
  - RAM: [available]
  - OS: [Linux/macOS/Windows]
- [ ] **Note in report:** "CPU baseline due to device unavailability; actual edge latency on Galaxy A31 is primary metric"
- [ ] Results saved to `results/cpu_benchmark.json`

**Specifications:**
- **Fallback option:** If Galaxy A31 unavailable
- **CPU specs:** Document processor, cores, RAM
- **Benchmark:** 100+ runs, report mean/median/P95
- **Format:** Same output as device benchmark for consistency
- **Caveat:** Note in paper that CPU is lower-bound (actual edge may differ)

**Dependencies:** FEATURE 6.2

**Effort:** Low (1 day)

---

#### **FEATURE 9.3: Deployment Package & Documentation**

**Description:** Create deployment-ready package with model, preprocessing code, and inference example.

**User Story:**  
As a practitioner, I need a deployment-ready package (model file, preprocessing pipeline, example inference code) so that I can easily deploy the student model on edge devices.

**Acceptance Criteria:**
- [ ] Create `deployment/` directory with:
  - `model_student_int8.tflite` — quantized model
  - `preprocessing.py` — image resize, normalize
  - `inference.py` — example usage
  - `requirements_edge.txt` — minimal deps for inference
- [ ] **Inference code example:**
  ```python
  import tensorflow as tf
  from preprocessing import preprocess_image
  
  def run_inference(image_path, model_path="model_student_int8.tflite"):
      # Load model
      interpreter = tf.lite.Interpreter(model_path=model_path)
      interpreter.allocate_tensors()
      
      # Preprocess image
      image = preprocess_image(image_path)  # (1, 224, 224, 3)
      
      # Inference
      input_details = interpreter.get_input_details()
      interpreter.set_tensor(input_details[0]['index'], image)
      interpreter.invoke()
      
      # Get outputs
      output_details = interpreter.get_output_details()
      predictions = interpreter.get_tensor(output_details[0]['index'])
      
      return predictions
  ```
- [ ] Document:
  - Model input/output specs (shape, dtype, range)
  - Preprocessing steps (resize, normalize, format)
  - Expected inference latency
  - Dependencies (TensorFlow Lite, numpy, PIL)
- [ ] Create `README_DEPLOYMENT.md`:
  - Setup instructions for mobile deployment
  - Integration guide for Android apps
  - Troubleshooting common issues
- [ ] Package: Zip/tar with model + code + docs

**Specifications:**
- **Output format:** TensorFlow Lite (.tflite)
- **Model size:** ~1.5 MB (INT8)
- **Input:** (1, 224, 224, 3), uint8 or float32
- **Output:** (1, 37), float32 logits
- **Dependencies:** TensorFlow Lite, numpy, PIL (minimal)
- **Documentation:** README, code comments, example scripts

**Dependencies:** FEATURE 6.2, 9.1

**Effort:** Low (1-2 days)

---

## 3. Resolved TBDs (from Planning.md)

| TBD | Planning Reference | **RESOLUTION** | Justification |
|-----|-------------------|---|---|
| Train/val/test split ratio | §9.1 | 60/20/20 (PlantVillage), 80/20 (PlantDoc train→val) | Standard ML split; stratified by class |
| Augmentation parameters | §9.1 | Jitter: [0.2, 0.2, 0.2], blur: σ∈[0.5,1.5], rotate: ±15° | Moderate intensity for crop disease recognition (avoid excessive distortion) |
| Random seed | §9.1 | **42** (locked) | Reproducibility; used across all randomization |
| Optimizer | §9.1 | **SGD with momentum=0.9, LR=0.01** | Standard for FL (avoid adaptive optimizers which cause non-IID issues) |
| Learning rate schedule | §9.1 | Constant (v1), optional decay (ablation) | Keep v1 simple; LR decay can be added if convergence plateaus |
| Teacher initialization | §9.1 | **ImageNet pretrained** | Strong initialization accelerates training, justifies use of ViT-Base |
| Student initialization | §9.1 | **ImageNet pretrained** (optional: test from scratch) | Pretrained easier to distill; ablate if time permits |
| KD temperature T | §9.1 | **4 (default), ablate: 2, 8, 16 if time** | Default T=4 standard in literature; ablation for sensitivity analysis |
| KD weight α | §9.1 | **0.5 (default), ablate: 0.3, 0.7 if time** | Balanced CE + KD; ablation for sensitivity analysis |
| Teacher model variant | §6.1 | **ViT-Base (primary), ablate EfficientNet-B3 if time** | ViT larger capacity, better generalization; EfficientNet smaller (comparison baseline) |
| Quantization calibration size | §9.4 | **500 random PlantVillage images** | Sufficient for representative statistics without excessive computation |
| Galaxy A31 benchmark settings | §9.4 | **num_runs=100, num_threads=4 (default cores)** | 100 runs for statistical stability; 4 threads typical for mobile |
| Early stopping criterion | §1.4 (optional) | **Disabled for v1 (100 fixed rounds)** | Baseline simplicity; optional ablation if plateau detected |
| Top-K gradient compression | §1.4 (optional) | **Disabled for v1** | Baseline bandwidth is acceptable (540 MB per client); optional ablation for scalability |
| Adaptive KD | §6.4 | **Optional ablation (on/off)** | Expected benefit ~0-1 pp on non-IID; implement if time permits |
| Channel pruning | FEATURE 6.3 | **Optional if INT8 alone doesn't meet latency** | INT8 usually sufficient; prune if P95 latency > 250 ms |
| Number of clients | §5.3 | **10 clients (locked)** | Manageable for v1; 540 MB communication budget acceptable |
| Non-IID Dirichlet α | §5.3 | **0.1 (strong non-IID)** | Standard in FL literature; provides challenging heterogeneity test |
| Local epochs E | §6.3 | **5 (default), ablate: 10 if time** | Balanced client drift vs communication efficiency |
| Batch size | §6.3 | **32 (locked)** | Matches mobile deployment constraints |

---

## 4. Minimum Viable Product (MVP) Scope (Locked)

**MVP = Minimum features needed to validate hypothesis and publish v1 paper.**

| Feature ID | Feature Name | Priority | MVP? |
|------------|-------------|----------|------|
| 2.1-2.5 | Data Pipeline | P0 | ✅ YES |
| 3.1-3.4 | Model Architecture | P0 | ✅ YES |
| 4.1-4.6 | Federated Learning Engine | P0 | ✅ YES |
| 5.1, 5.3 | Standard KD + Integration | P0 | ✅ YES |
| 5.2 | Adaptive KD | P2 | ❌ NO (optional ablation) |
| 6.1-6.2 | Quantization + TFLite Export | P1 | ✅ YES |
| 6.3 | Pruning | P2 | ❌ NO (optional if needed) |
| 7.1-7.5 | Evaluation & Metrics | P1 | ✅ YES |
| 8.1-8.3 | Reproducibility & Config | P2 | ✅ YES |
| 8.4 | W&B Integration | P2 | ❌ NO (optional) |
| 9.1-9.3 | Deployment & Benchmarking | P2 | ✅ YES (at least CPU fallback) |

**MVP Feature Count:** 18 features (8 from baselines + 4 optional ablations)  
**Estimated MVP Effort:** 30-40 days (engineering) + 20-30 days (training/evaluation on cloud)

---

## 5. Implementation Roadmap (Phases)

### **Phase 1: Foundation (Days 1-10)**
- [ ] FEATURE 2.1-2.5: Data pipeline + sample subset
- [ ] FEATURE 3.1-3.4: Model architecture + factory
- [ ] FEATURE 8.1-8.3: Config + reproducibility

**Deliverable:** Data ready, models loadable, config system working. First training run can execute (no FL yet).

---

### **Phase 2: Core Federated Learning (Days 11-20)**
- [ ] FEATURE 4.1-4.6: Server, client, training loop, non-IID, experiment manager
- [ ] FEATURE 5.1, 5.3: KD loss + integration

**Deliverable:** End-to-end federated training works. FedAvg + FedProx baselines runnable.

---

### **Phase 3: Evaluation & Optimization (Days 21-35)**
- [ ] FEATURE 6.1-6.2: Quantization + TFLite export
- [ ] FEATURE 7.1-7.5: Cross-domain eval, per-client tracking, baselines, analysis
- [ ] FEATURE 9.1-9.3: Device benchmarking, deployment package

**Deliverable:** All experiments runnable, metrics computed, deployment-ready model.

---

### **Phase 4: Polish & Optional Ablations (Days 36-50, if time)**
- [ ] FEATURE 5.2: Adaptive KD ablation
- [ ] FEATURE 6.3: Pruning ablation
- [ ] FEATURE 8.4: W&B integration
- [ ] Additional ablations: LR decay, student initialization, teacher variants

**Deliverable:** Comprehensive ablations, publication-ready results.

---

## 6. Success Criteria (Unchanged from Planning)

| Criterion | Target | Status |
|-----------|--------|--------|
| Target-domain macro-F1 (FedProx+KD) | ≥ FedAvg by +1.5 pp | TBD (validation phase) |
| Domain gap reporting | Mandatory for all methods | TBD (FEATURE 7.1) |
| Student model size (INT8) | ≤ 10 MB | ✅ Expected ~1.5 MB |
| Edge latency (Galaxy A31 or CPU) | ≤ 250 ms | TBD (FEATURE 9.1/9.2) |
| Communication tracking | Report MB/round, total, time estimates | TBD (FEATURE 4.5) |
| Reproducibility | Config-driven, seeds logged, versions tracked | TBD (FEATURE 8.1-8.3) |

---

## 7. Dependencies & Critical Path

```
DATA PIPELINE (2.1-2.5)
        ↓
MODEL ARCHITECTURE (3.1-3.4)
        ↓
    ┌───┴────┐
    ↓        ↓
 CONFIG     FEDERATED LEARNING (4.1-4.6)
 (8.1)             ↓
    ↓        KD LOSS (5.1, 5.3)
    ↓             ↓
REPRODUCIBILITY  TRAINING LOOP (4.3)
(8.2-8.3)        ↓
    ↓        EVALUATION (7.1-7.5)
    ├─────────┤
          ↓
OPTIMIZATION (6.1-6.2)
    ↓
DEPLOYMENT (9.1-9.3)
```

**Critical path:** Data → Models → Federated Learning → Training → Evaluation  
**Estimated critical path time:** ~15-20 days coding + 20-30 days cloud training/GPU time = 35-50 days total

---

## 8. Risk Mitigation

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|-----------|
| Cloud GPU quota exhausted | Medium | High | Use Kaggle (better quota), stagger experiments |
| Model doesn't reach +1.5 pp target | Medium | High | Validate domain gap first (§4.2), ablate (larger teacher?) |
| No access to Galaxy A31 | Low-Medium | Medium | Implement CPU fallback (9.2), still publish with caveat |
| Data loading bottleneck | Low | Medium | Use Kaggle native datasets (no download), preload on GPU |
| Non-IID results noisy (Dirichlet variance) | Low | Medium | Run multiple seeds, report confidence intervals |
| Quantization hurts accuracy too much | Low | Medium | Use QAT (Quantization-Aware Training) if needed (future work) |

---

## 9. Next Steps (Immediate Actions)

1. **Review this FEATURE.md** with team/advisor
2. **Finalize remaining design decisions** (if any TBDs remain unclear)
3. **Begin Phase 1 implementation:**
   - Set up data pipeline (FEATURE 2.1-2.5)
   - Implement model factory (FEATURE 3.1-3.4)
   - Set up config system (FEATURE 8.1)
4. **Push to GitHub:** Commit FEATURE.md and initialize repo structure
5. **Set up cloud environment:** Kaggle account with PlantVillage/PlantDoc datasets mounted
6. **Move to Step 3 (Design & Architecture)** once features are clear

---

## Appendix A: Feature Checklist (For Implementation)

- [ ] 2.1: PlantVillage data loader
- [ ] 2.2: PlantDoc data loader  
- [ ] 2.3: Train/val/test splits
- [ ] 2.4: Augmentation pipeline
- [ ] 2.5: Sample subset
- [ ] 3.1: Teacher ViT-Base
- [ ] 3.2: Student MobileNetV3
- [ ] 3.3: Model serialization
- [ ] 3.4: Model factory
- [ ] 4.1: FedAvg server
- [ ] 4.2: Federated client
- [ ] 4.3: Training orchestration
- [ ] 4.4: Non-IID sampler
- [ ] 4.5: Communication tracker
- [ ] 4.6: Experiment manager
- [ ] 5.1: KD loss
- [ ] 5.2: Adaptive KD (optional)
- [ ] 5.3: Teacher-student integration
- [ ] 6.1: INT8 quantization
- [ ] 6.2: TFLite export
- [ ] 6.3: Pruning (optional)
- [ ] 7.1: Cross-domain evaluation
- [ ] 7.2: Per-client tracking
- [ ] 7.3: Baseline methods
- [ ] 7.4: Confusion matrix & per-class analysis
- [ ] 7.5: Statistical significance
- [ ] 8.1: Config management
- [ ] 8.2: Reproducibility logging
- [ ] 8.3: Results organization
- [ ] 8.4: W&B integration (optional)
- [ ] 9.1: Device benchmarking
- [ ] 9.2: CPU fallback benchmarking
- [ ] 9.3: Deployment package

---

## Appendix B: Paper Outline (Reference)

**Working Title:** *Federated Learning with Knowledge Distillation for Lightweight Crop Disease Recognition on Edge Devices Under Domain Shift*

1. **Introduction:** Privacy-preserving FL + domain shift challenge in crop disease recognition
2. **Related Work:** FL (FedAvg, FedProx), KD, domain adaptation, edge ML
3. **Method:** FL framework + KD integration + non-IID evaluation
4. **Experiments:**
   - Baseline domain gap: source vs target
   - FedAvg vs FedProx stability under non-IID
   - KD benefit (with/without)
   - FedProx+KD (full method) vs baselines
   - Communication/edge efficiency trade-offs
5. **Results:** Tables + figures + per-class analysis
6. **Discussion:** Insights on FL + domain shift, scalability, limitations
7. **Conclusion & Future Work:** Next steps (pruning, compression, multi-site FL)

---

**Document Status:** ✅ READY FOR IMPLEMENTATION  
**Next Document:** DESIGN.md (Step 3) — Architecture & module interfaces  
**Approval:** Awaiting team/advisor review before Phase 1 implementation starts

