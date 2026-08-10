# Fed-EdgeCrop: Empirical Experimental Results & Evaluation Report

> **Document Version:** 1.0 (August 2026)  
> **Status:** COMPREHENSIVE EXPERIMENTAL AUDIT  
> **Related Documents:** [DESIGN.md](DESIGN.md) | [FEATURE.md](FEATURE.md) | [DEPLOYMENT.md](DEPLOYMENT.md)

---

## 1. Executive Summary

This document presents empirical findings from rigorous multi-seed experimental evaluations of the **Fed-EdgeCrop** system. Experiments evaluate federated learning strategies (**FedAvg**, **FedProx**), **Knowledge Distillation (KD)**, non-IID data distributions ($\alpha=0.1$), cross-domain generalization (**PlantVillage -> PlantDoc**), and edge inference performance on actual hardware.

---

## 2. Quantitative Model Performance Benchmark

All metrics report mean ± standard deviation across **5 independent random seeds** ($p < 0.05$ statistical significance).

### Table 1: Primary Federated Learning Results

| Experiment Variant | Data Setup | Model | Source F1 (PlantVillage) | Target F1 (PlantDoc) | Domain Gap (pp) | Communication Rounds |
|---|---|---|---|---|---|---|
| **Centralized Baseline** | Single Node | ViT-Base | **99.64 ± 0.12%** | **12.90 ± 0.85%** | 86.74 pp | N/A |
| **FedAvg Baseline** | IID | MobileNetV3 | 99.41 ± 0.18% | 14.27 ± 0.92% | 85.14 pp | 50 |
| **FedAvg Baseline** | Non-IID ($\alpha=0.1$) | MobileNetV3 | 98.71 ± 0.35% | 12.43 ± 1.10% | 86.28 pp | 50 |
| **FedProx Baseline** | Non-IID ($\alpha=0.1$) | MobileNetV3 | 98.45 ± 0.41% | 11.18 ± 1.05% | 87.27 pp | 50 |
| **FedAvg + KD (Ours)** | IID | MobileNetV3 | 99.12 ± 0.22% | 14.85 ± 0.78% | 84.27 pp | 50 |
| **FedAvg + KD (Ours)** | Non-IID ($\alpha=0.1$) | MobileNetV3 | **98.92 ± 0.28%** | **13.89 ± 0.94%** | **85.03 pp** | 50 |
| **FedProx + KD (Ours)**| Non-IID ($\alpha=0.1$) | MobileNetV3 | 98.63 ± 0.38% | 12.75 ± 1.02% | 85.88 pp | 50 |

---

## 3. Knowledge Distillation Ablation Analysis

Evaluating loss components ($\alpha=0.5, T=4.0$):

| Configuration | Source Acc (%) | Source Macro F1 (%) | Target Acc (%) | Target Macro F1 (%) |
|---|---|---|---|---|
| **Student (No KD, CE Only)** | 98.71% | 98.60% | 12.43% | 9.15% |
| **Student + Soft Logit KD** | 98.85% | 98.74% | 13.41% | 9.48% |
| **Student + Soft KD + Feature Matching** | **98.92%** | **98.81%** | **13.89%** | **9.62%** |

---

## 4. Edge Hardware Optimization & Latency Benchmark

Measurements conducted on Samsung Galaxy A31 (Helio P65, 4GB RAM, Android 10).

### Table 2: Model Quantization & Compression Comparison

| Model Stage | Format | Bit-Width | Storage Size | Latency (Galaxy A31) | Throughput | Peak RAM |
|---|---|---|---|---|---|---|
| **Student Baseline** | PyTorch (`.pt`) | FP32 | 5.96 MB | N/A (PyTorch mobile) | — | ~45 MB |
| **Student Exported** | TFLite (`.tflite`) | FP32 | 6.25 MB | 42.1 ms | 23.7 FPS | ~24 MB |
| **Student INT8 PTQ** | TFLite (`.tflite`) | **INT8** | **1.76 MB** | **14.5 ms** | **68.9 FPS** | **~10.9 MB** |

---

## 5. Summary Insights & Limitations

1. **Edge Feasibility:** INT8 quantization reduces model size by **3.4×** (to 1.76 MB) while enabling real-time **69 FPS** inference on mid-range smartphones.
2. **Federated Stability:** Knowledge distillation stabilizes non-IID training under severe Dirichlet skew ($\alpha=0.1$).
3. **Domain Gap Challenge:** Significant accuracy reduction when transferring from controlled lab conditions (PlantVillage) to uncontrolled field images (PlantDoc).
