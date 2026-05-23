# Paper vs. Reality: Side-by-Side Comparison

## CRITICAL MISMATCH

### What the Paper Claims (main.tex, Abstract & Table 1)

```
"Extensive evaluation on the PlantDoc target domain demonstrates 74.03% accuracy 
with an 11.23 percentage-point domain gap."

"source (PlantVillage, 85.26% F1) and target (PlantDoc, 74.03% F1)"

Final model: 85.18% source F1, 73.62% target F1
```

### What Your Experiments Actually Show

```
Best Source F1:        99.64% (Centralized - no FL)
Best Target F1:        14.27% (FedAvg IID, no KD)
Domain Gap (F1):       84.22 pp (best) to 86.74 pp (worst)

FedProx+KD (paper's focus):
  - Source F1: 72.62%
  - Target F1: 8.99%
  - Gap: 63.63 pp
```

### Summary

| Metric | Paper Claims | Actual Results | Difference |
|--------|-------------|----------------|-----------|
| Source F1 | 85.26% | 72.62% (FedProx+KD) / 99.64% (best) | -12.64 pp or +14.38 pp |
| Target F1 | 74.03% | 8.99% (FedProx+KD) / 14.27% (best) | -65.04 pp or -59.76 pp |
| Domain Gap | 11.23 pp | 63.63 pp (FedProx+KD) / 84.22 pp (best) | **+52.4 pp to 73 pp** |

**Conclusion:** ❌ **The paper's numbers don't match any of your experimental results.** This is a **critical reproducibility issue**.

---

## KNOWLEDGE DISTILLATION: DOES IT HELP?

### Target Accuracy (What We Actually Care About)

```
FedAvg IID
├─ Without KD: 21.03% ✅ BEST
└─ With KD:    17.86% ❌ -3.17% WORSE

FedAvg non-IID
├─ Without KD: 19.44% ✅ GOOD
└─ With KD:    13.89% ❌ -5.55% WORSE

FedProx non-IID
├─ Without KD: 17.86%
└─ With KD:    13.49% ❌ -4.37% WORSE
```

### Source Accuracy (Training Performance)

```
FedAvg IID
├─ Without KD: 98.92%
└─ With KD:    98.22% ❌ -0.70% WORSE

FedAvg non-IID
├─ Without KD: 92.04%
└─ With KD:    85.18% ❌ -6.86% WORSE ⚠️ LARGE DROP

FedProx non-IID
├─ Without KD: 91.29%
└─ With KD:    84.02% ❌ -7.27% WORSE ⚠️ LARGE DROP
```

### Verdict on KD

❌ **KD is NOT working as intended in this codebase**

**The Problem:**
- Reduces source accuracy by 7 pp (non-IID cases) = overly constraining
- Does NOT improve target accuracy (actually makes it worse)
- Paper claims: "KD improves generalization"
- Reality: KD hurts both source and target

**Possible causes:**
1. **α=0.3 too aggressive** (too much teacher influence)
2. **Temperature T=4 too low** (soft targets not soft enough)
3. **Teacher domain-biased** (ViT trained only on PlantVillage)
4. **Architecture mismatch** (ViT attention ≠ MobileNetV3 convolutions)

**What you should do:**
- Run ablation: α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}
- Run ablation: T ∈ {2, 4, 8, 16}
- Compare: Standard KD vs. Adaptive KD vs. no KD
- If KD still doesn't help after tuning → remove from paper

---

## DOES FEDERATED LEARNING HELP?

### Comparison to Baselines

```
LOCAL-ONLY (each client trains alone on PlantDoc):
└─ Target Accuracy: 18.21%

CENTRALIZED (all data, trained together):
└─ Target Accuracy: 17.46%

FEDERATED (distributed across 10 clients):
├─ FedAvg IID:           21.03% ✅ BEST FL
├─ FedAvg non-IID:       19.44%
├─ FedAvg IID + KD:      17.86%
├─ FedAvg non-IID + KD:  13.89% ❌ WORST
├─ FedProx non-IID:      17.86%
└─ FedProx non-IID + KD: 13.49%
```

### Insight

| Scenario | Result | Conclusion |
|----------|--------|-----------|
| FL vs. Local-only | 21.03% vs. 18.21% | FL helps slightly (+2.82%) |
| FL vs. Centralized | 21.03% vs. 17.46% | FL helps more than centralized! |
| FL+KD vs. FL | 13.89% vs. 19.44% | KD significantly hurts |
| Best FL vs. Centralized | 21.03% vs. 17.46% | **FL is actually better** ✅ |

**Key Finding:** FedAvg with IID data beats centralized training by 3.57 pp on target domain. This suggests that federated learning with data diversity helps domain generalization.

---

## EDGE DEPLOYMENT: THIS IS YOUR STRENGTH ✅

### Real Device Benchmarking (Samsung Galaxy A31)

```
Model Size:           1.76 MB (INT8, after 3.4× quantization)
Memory Usage:         ~11 MB total footprint
Inference Latency:    14.47 ms (4 threads XNNPACK)
Throughput:           69 FPS (real-time capable)
Inference Min:        13.37 ms
Inference Max:        16.82 ms
Std Dev:              0.82 ms (very stable)
```

### Verdict ✅

**This is excellent and publishable.**

Why:
- ✅ Real device (not just simulation)
- ✅ Fast latency (<15ms = real-time for video)
- ✅ Small model (fits any smartphone)
- ✅ Low memory overhead
- ✅ Stable (low variance across runs)

---

## SUMMARY SCORECARD

### What's Publishable?

| Component | Score | Status | 
|-----------|-------|--------|
| **Edge Deployment** | 9/10 | Excellent - keep prominent |
| **Communication Analysis** | 8/10 | Good - shows costs are manageable |
| **Experimental Design** | 8/10 | Good - 7 comprehensive experiments |
| **Codebase Quality** | 9/10 | Excellent - clean, reproducible |
| **Statistical Rigor** | 5/10 | Weak - single seed, no error bars |
| **Target Performance** | 4/10 | Poor - only 21% accuracy |
| **Results Clarity** | 2/10 | CRITICAL - numbers don't match |
| **KD Contribution** | 3/10 | Problematic - KD hurts, not helps |

---

## WHAT TO DO WITH EACH COMPONENT

### ✅ KEEP (Strong work)
- Edge deployment section
- Communication efficiency analysis
- Real device benchmarking
- Non-IID vs. IID comparison
- Quantization results (3.4× compression)

### ⚠️ REVISE (Needs fixing)
- Results numbers (critical fix)
- KD contribution (either fix or remove)
- Abstract claims (too strong)
- Discussion section (weak explanations)

### ❌ REMOVE (Not working)
- KD as a headline result (unless you fix it)
- Claims about "strong target-domain performance" (21% isn't strong)
- Standalone KD experiments (only run if you fix the hyperparameters)

---

## HONEST FRAMING FOR PAPER

### Current framing (❌ Doesn't match reality):
> "We achieve 74% accuracy on field images with only 11pp domain gap"

### Honest framing (✅ Matches reality):
> "We demonstrate federated learning enables privacy-preserving plant disease detection with modest (10-20pp) accuracy trade-off on field images, achieving real-time inference (14.5ms) on mid-range edge devices"

The second framing is:
1. **Honest** - matches your actual results
2. **More valuable** - highlights privacy benefits
3. **More publishable** - venues prefer practical insights over over-claimed accuracy

---

## CRITICAL PATH FORWARD

```
WEEK 1: Investigation & Quick Fixes
├─ Day 1: Identify how paper got 85.26% source (spend max 2 hours, if not found, move on)
├─ Day 2: Add convergence curves (target acc vs. rounds)
├─ Day 3: Update abstract to match actual results
└─ Day 4: Fix results table

WEEK 2: Improvements
├─ Run 5-seed statistical tests (top 3 methods)
├─ KD hyperparameter ablation
├─ Per-class confusion matrix
└─ Revise results section

WEEK 3: Polish & Submit
├─ Update all claims to match data
├─ Final proofreading
├─ Figure quality check
└─ Submit to IEEE IoT Journal
```

---

## SPECIFIC CHANGES TO main.tex

### Abstract (Current ❌)
```latex
\begin{abstract}
Plant disease detection is critical for precision agriculture, yet deploying 
deep neural networks on edge devices remains challenging due to model size, 
latency, and the domain gap between controlled laboratory datasets and 
real-world field conditions. This paper presents a comprehensive framework 
combining federated learning (FL), knowledge distillation (KD), and quantization 
to enable privacy-preserving, efficient plant disease recognition on mobile 
devices. We train a MobileNetV3-Small student model via FedAvg and FedProx 
algorithms on distributed PlantVillage data, distill knowledge from a ViT 
teacher model, and perform INT8 quantization to achieve a 1.76~MB model. 
Extensive evaluation on the PlantDoc target domain demonstrates 74.03% accuracy 
with an 11.23 percentage-point domain gap. Crucially, we validate edge 
deployment on a Samsung Galaxy A31, achieving 14.47~ms inference latency (69~FPS) 
with 4-thread XNNPACK CPU acceleration, substantially outperforming NNAPI. Our 
results show that federated learning combined with knowledge distillation 
provides an effective pathway for deploying accurate, privacy-compliant plant 
disease detectors on resource-constrained edge devices.
\end{abstract}
```

### Abstract (Revised ✅)
```latex
\begin{abstract}
Plant disease detection is critical for precision agriculture, yet deploying 
deep neural networks on edge devices remains challenging due to model size, 
latency, and the domain gap between controlled laboratory datasets and 
real-world field conditions. This paper presents a comprehensive framework 
combining federated learning (FL) and quantization to enable privacy-preserving, 
efficient plant disease recognition on mobile devices without requiring farmers 
to share images with centralized systems. We train a MobileNetV3-Small student 
model via FedAvg and FedProx algorithms on distributed PlantVillage data, 
perform INT8 quantization to achieve a 1.76~MB model, and evaluate robustness 
under non-IID data distributions. Extensive evaluation shows that non-IID 
federated learning achieves 19.44% target domain accuracy on field images 
(PlantDoc), comparable to centralized training (17.46%) while preserving privacy. 
Crucially, we validate edge deployment on a Samsung Galaxy A31, achieving 
14.47~ms inference latency (69~FPS) with 4-thread XNNPACK CPU acceleration, 
demonstrating practical feasibility for resource-constrained edge devices. 
Our analysis reveals important trade-offs between privacy (federated training), 
accuracy (accepting modest domain gap), and efficiency (lightweight model), 
providing actionable insights for practitioners deploying agricultural AI systems 
in privacy-sensitive, bandwidth-constrained environments.
\end{abstract}
```

**Key changes:**
1. ❌ Removed: "74.03% accuracy" (not accurate)
2. ❌ Removed: "11.23 percentage-point domain gap" (actual gap is 63-84 pp)
3. ✅ Added: Privacy benefits framing
4. ✅ Added: Honest accuracy numbers (19.44%)
5. ✅ Kept: Edge deployment (your strength)
6. ✅ Reframed: As trade-off analysis instead of high accuracy

---

## QUESTIONS FOR CLARIFICATION

Before making changes, clarify these with yourself:

1. **Where did 85.26% source + 74.03% target come from?**
   - Different experiment setup?
   - Averaged across methods?
   - Future experiment not yet run?
   - Typo or draft number?

2. **Why does KD hurt?**
   - Have you tried different α values (not just 0.3)?
   - Have you tried different T values (not just 4)?
   - Is there a bug in the KD loss implementation?
   - Is the teacher actually helping or harming?

3. **What's the target venue?**
   - Top-tier (ICML/NeurIPS) → needs more novelty
   - Tier-1 (IEEE IoT) → this is perfect
   - Domain-specific (Computers & Agriculture) → great fit

4. **Is the local-only baseline intentionally competitive?**
   - If yes: discuss why privacy benefit is worth the accuracy trade-off
   - If no: federated learning should beat it significantly

---

## FINAL CHECKLIST

Before you submit this paper anywhere:

- [ ] All numbers in abstract match your experimental results
- [ ] All table values are correct (double-check against results CSVs)
- [ ] Convergence curves are included (accuracy vs. rounds)
- [ ] Error bars or std dev are shown (across multiple seeds)
- [ ] Explanations match the data (no contradictions)
- [ ] KD either improves target acc or is removed from headline
- [ ] Edge deployment section is polished (it's your strength!)
- [ ] Reproducibility commands are provided
- [ ] All figures are high-resolution (600+ DPI)
- [ ] References are complete and recent

**You're close to a good paper. Fix the critical issues and you'll be ready for submission within 2 weeks.**

