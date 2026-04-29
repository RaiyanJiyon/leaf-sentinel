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

### 5.1 Datasets
- **Source (lab / base):** PlantVillage (used for pre-training or warm-start).
- **Target (field / real-world):** choose one:
	- **PlantDoc** (often more “in-the-wild”; best fit if you choose *detection*)
	- A self-curated “in-the-wild” subset (noisy backgrounds, variable lighting)

**Selected for v1 (classification):** use a *classification-compatible* target set (either a self-curated subset or a PlantDoc-derived classification subset with a clearly documented label mapping and filtering).

### 5.2 Domain gap evaluation (required)
Evaluate generalization Source → Target and report the delta explicitly (not just absolute scores).

### 5.3 Non-IID client splits (required)
Simulate clients so each client has a skewed distribution (e.g., by crop type / geography). Keep an IID split as a baseline sanity check.

---

## 6) Method overview (baseline → full system)

### 6.1 Models
- **Teacher (cloud / strong):** ViT-Base (for reproducibility).
- **Student (edge / lightweight):** MobileNetV3-Small (default).

### 6.2 Knowledge distillation (required)
Student learns from teacher outputs (soft targets). KD must be ablated (on/off).

### 6.3 Federated learning (baseline first)
- **Baseline:** FedAvg
- **Optional:** FedProx (only if ablation shows it helps non-IID stability)

### 6.4 One “sharp edge” (optional novelty lever)

To avoid a generic “engineering-only” story, pick **one** differentiator (still Q2-friendly).

- [x] **Adaptive KD under non-IID** (recommended): dynamically weight KD loss per client (and/or per batch) based on teacher confidence or client data skew.
- [ ] **Domain-aware FL analysis:** separate clients by domain (lab vs field) and study aggregation impact.
- [ ] **Communication-efficient KD:** distill only selected logits/features to reduce communication.

If you pick Adaptive KD, the simplest implementation is a weighted KD loss:

$$
\mathcal{L} = \mathcal{L}_{\text{CE}}(y, p_s) + \lambda(x)\, T^2\, \mathrm{KL}(\sigma(z_t/T)\,\|\,\sigma(z_s/T))
$$

where $\lambda(x)$ increases when the teacher is confident (or decreases when uncertain), so noisy target-domain samples don’t over-trust the teacher.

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

### 7.4 Minimum baseline set (must-have)
- Centralized training (upper bound)
- Local-only training (no FL)
- FedAvg without KD
- KD without FL (central KD or local KD depending on setup)
- Full method

### 7.5 Ablations (must-have)
- Remove KD
- Remove chosen optimization (quantization/pruning/sparse updates)
- IID vs non-IID client splits
- Source-only vs Source→Target evaluation

### 7.6 Trade-off table (include in final report)

| Method | Source (macro-F1) | Target (macro-F1) | Model size (MB) | Comm/round (MB) | Total comm (MB) | Latency (ms) |
|-------|--------------:|--------------:|----------------:|----------------:|----------------:|-------------:|
| Centralized | TBD | TBD | TBD | — | — | TBD |
| Local-only | TBD | TBD | TBD | 0 | 0 | TBD |
| FedAvg | TBD | TBD | TBD | TBD | TBD | TBD |
| KD-only | TBD | TBD | TBD | — | — | TBD |
| Full method | TBD | TBD | TBD | TBD | TBD | TBD |

---

## 8) Success criteria (definition of “done”)

These are the v1 targets chosen for a Q2-ready paper.

- **Target-domain macro-F1:** Full method ≥ FedAvg (no KD) by **+2.0 pp** (absolute) on the target dataset.
- **Domain gap reporting:** report Source macro-F1 vs Target macro-F1 for every method (explicit deltas).
- **Student footprint:** INT8 student model file size ≤ **10 MB**.
- **Edge runtime:** batch=1, 224×224 input, median latency ≤ **250 ms** per image on Samsung Galaxy A31 (state Android version, threads, and benchmarking procedure).
- **Communication accounting:** report MB/round + total MB/client for all FL runs (even if quantization is the only optimization lever).
- **Reproducibility:** one config-driven command/script reproduces key tables (saves config, seeds, metrics, and checkpoints).

---

## 9) Proposed repo structure (implementation map)

```text
fed-edge-crop/
├── core/
│   ├── federated_server.py    # Global model aggregation (FedAvg/FedProx)
│   ├── federated_client.py    # Local training & optional compression logic
│   └── distillation_loss.py   # Teacher-Student knowledge transfer
├── models/
│   ├── teacher_vit.py         # Teacher model
│   ├── student_mobilenet.py   # Student model
│   └── custom_blocks.py       # (Optional) lightweight blocks
├── optimization/
│   ├── hardware_quantizer.py  # (Optional) PTQ export
│   └── structured_pruning.py  # (Optional) channel pruning
├── deployment/
│   ├── edge_benchmarking.py   # Run latency/memory benchmarks
│   └── energy_profiler.py     # Optional: power/energy logic
├── evaluation/
│   ├── cross_domain_test.py   # Lab vs Field generalization analysis
│   └── xai_interpretability.py # Optional: Grad-CAM audit
```

---

## 10) Risks & mitigations

- **Dataset/task mismatch (PlantVillage vs PlantDoc):** lock task in Section 1.1; if using PlantDoc for classification, define how labels/ROIs are derived.
- **Target-domain collapse:** include strong augmentation (lighting, blur, noise) and optionally small target fine-tuning; report it transparently.
- **Edge measurement availability:** if no device is available, downgrade the “real device” claim explicitly and publish CPU-baseline only (but this reduces credibility). Prefer borrowing any single device (Android phone, Raspberry Pi, Jetson).

---

## 11) SDLC mapping (7 steps)

1. **Planning:** this document (scope + hypothesis + experiment plan)
2. **Requirements:** `FEATURE.md`
3. **Design:** architecture + interfaces (server/client/model/config)
4. **Implementation:** training pipeline + FL simulator + KD + chosen optimization
5. **Testing/Validation:** reproducibility + metrics sanity checks + key ablations
6. **Deployment:** export student model + edge benchmark script
7. **Maintenance:** documentation, configs, experiment logs

---

## Next action (to feel fully sure)

Run the project using the locked scope above, then replace the `TBD` entries in the trade-off table with your measured values.
 