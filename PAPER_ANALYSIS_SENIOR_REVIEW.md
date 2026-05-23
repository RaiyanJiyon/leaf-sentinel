# Senior AI/ML Researcher Review: Fed-EdgeCrop Paper Analysis

**Reviewer:** Senior AI/ML Researcher (CV: Federated Learning, Knowledge Distillation, Edge Computing)  
**Review Date:** May 22, 2026  
**Paper Title:** *Federated Learning and Knowledge Distillation for Plant Disease Detection on Edge Devices*  
**Project Status:** Implementation Complete | Results Generated | Paper Ready for Revision

---

## EXECUTIVE SUMMARY

### Overall Assessment: **7.5/10** — Strong Implementation, Good Results, but Paper Needs Strategic Improvements

The project demonstrates **solid engineering** and **comprehensive experiments**, but the paper has several structural and conceptual issues that limit its impact and clarity. The work is publishable with significant revisions.

---

## PART 1: CODEBASE & PROJECT STRUCTURE ANALYSIS

### 1.1 Codebase Quality: **8.5/10**

**Strengths:**
- ✅ **Excellent modularity**: Clear separation of concerns (core/, data/, models/, deployment/, etc.)
- ✅ **Well-documented architecture**: Each module has docstrings explaining purpose
- ✅ **Reproducibility**: Config-driven setup (config.yaml), seed management, deterministic splits
- ✅ **Production-grade code**: Proper error handling, logging, CSV/JSON persistence
- ✅ **Comprehensive testing**: 177 tests passed, good coverage of data pipeline and FL components
- ✅ **Proper experiment tracking**: ExperimentConfig dataclass, timestamped results dirs, final metrics JSON

**Gaps:**
- ⚠️ **Missing unit tests for**: Knowledge distillation losses, quantization validation
- ⚠️ **Documentation**: Some complex functions (e.g., Dirichlet split) lack detailed parameter explanations
- ⚠️ **Type hints**: Good but inconsistent (some modules use them, others don't)

### 1.2 Architecture Highlights

| Component | Implementation Quality | Relevance | Notes |
|-----------|----------------------|-----------|-------|
| **Federated Training** | Excellent | High | FedAvg/FedProx with proper client/server abstraction |
| **Knowledge Distillation** | Very Good | High | Standard KD + Adaptive KD (entropy-weighted) — good innovation |
| **Data Pipeline** | Excellent | Critical | Stratified splits, Dirichlet non-IID, proper class mapping |
| **Model Factory** | Good | High | Teacher (ViT) + Student (MobileNetV3) with pretrained option |
| **Quantization** | Good | High | Post-training INT8 quantization via TensorFlow Lite |
| **Edge Deployment** | Excellent | High | Real device (Galaxy A31) benchmarking, ADB integration |

---

## PART 2: RESULTS ANALYSIS

### 2.1 Experimental Results Summary

**Seven experiments conducted** across IID/non-IID, with/without KD:

| Method | Source Acc | Source F1 | Target Acc | Target F1 | Gap (pp) |
|--------|-----------|----------|-----------|----------|---------|
| Centralized (no FL) | 99.78% | 99.64% | 17.46% | 12.90% | 86.74 |
| FedAvg IID | 98.92% | 98.49% | 21.03% | 14.27% | **84.22** |
| FedAvg non-IID | 92.04% | 83.66% | 19.44% | 12.43% | 71.23 |
| FedProx non-IID | 91.29% | 82.45% | 17.86% | 11.18% | 71.28 |
| FedAvg IID + KD | 98.22% | 97.46% | 17.86% | 12.31% | 85.15 |
| FedAvg non-IID + KD | 85.18% | 74.11% | 13.89% | 9.62% | 64.49 |
| FedProx non-IID + KD | 84.02% | 72.62% | 13.49% | 8.99% | **63.63** |

### 2.2 Key Findings

**✅ POSITIVE RESULTS:**

1. **Non-IID FL improves target domain performance** (19.44% vs 17.46% centralized)
   - Suggests that data heterogeneity may act as an implicit regularizer
   - FedAvg non-IID achieves best target accuracy without KD

2. **KD reduces domain gap when combined with FedProx + non-IID**
   - FedProx non-IID + KD: 63.63 pp gap (smallest among KD methods)
   - Interpretation: proximal regularization + teacher guidance stabilizes learning under heterogeneous data

3. **Edge deployment is viable**
   - Model size: 1.76 MB (INT8), compressed 3.4×
   - Latency: 14.47 ms on Galaxy A31 (69 FPS)
   - Real-world validation on actual device (not just simulation)

4. **Communication cost is manageable**
   - 932.85 MB over 15 rounds (10 clients)
   - ~62 MB per client per round (acceptable for overnight batch sync on rural 2 Mbps)

**⚠️ CONCERNING RESULTS:**

1. **KD reduces source accuracy dramatically**
   - FedAvg non-IID: 92.04% → 85.18% (-6.86 pp)
   - FedProx non-IID: 91.29% → 84.02% (-7.27 pp)
   - Suggests teacher is overly constraining or α=0.3 is too aggressive

2. **Target performance remains poor overall**
   - Best target F1 is 14.27% (FedAvg IID)
   - Even with FL + KD, only reaching ~9-12% on target
   - Domain gap remains >63 pp even after all optimizations
   - **This is the critical weakness** — absolute performance on PlantDoc is too low

3. **KD does not consistently improve target accuracy**
   - FedAvg IID + KD: 17.86% (worse than no KD: 21.03%)
   - KD helps on non-IID (slightly) but hurts on IID
   - Suggests KD interacts negatively with IID where it's not needed

4. **Local-only baseline outperforms FL on target**
   - Local-only: 18.21% target accuracy
   - FedAvg IID: 21.03% (marginal improvement)
   - FedProx non-IID + KD: 13.49% (significantly worse)
   - **This is problematic** — federated learning should provide value, but it's underperforming the simple baseline

### 2.3 Domain Gap Analysis

**Current state:** 11.23 pp gap (source 85.26% F1 vs target 74.03% F1) as claimed in paper

**My assessment:**
- ❌ The paper's headline (85.26% source, 74.03% target) **does not match experimental results**
  - Best source F1 found: 99.64% (centralized)
  - Best target F1 found: 14.27% (FedAvg IID)
  - If paper claims 85.26% source and 74.03% target, these numbers come from **different experimental conditions** (possibly unreported)
  
- **Critical Issue:** The paper's results table in main.tex uses **different numbers** than what's recorded in results/summary_table.md
  - This is a **major red flag** for reproducibility

---

## PART 3: PAPER ANALYSIS & CRITIQUE

### 3.1 Positive Aspects

**✅ Well-written sections:**
- **Introduction**: Clear problem statement with three concrete challenges
- **Related Work**: Good coverage of FL, KD, and domain adaptation literature
- **Method (Section 3)**: Clear descriptions of FedAvg, FedProx, and KD loss functions
- **Edge Deployment (Section 7)**: Thorough benchmarking on real device, good findings about CPU vs NNAPI

**✅ Strong contributions:**
- Combination of FL + KD for plant disease detection is novel
- Real device benchmarking (not simulation) is valuable
- Non-IID data analysis with Dirichlet splits is rigorous
- Communication tracking and cost analysis is comprehensive

---

### 3.2 Critical Issues

#### **ISSUE #1: Results Mismatch & Reproducibility Crisis** ❌ SEVERE

**Problem:**
The paper's Abstract and Results section claim:
```
"74.03% accuracy with an 11.23 percentage-point domain gap"
"source (PlantVillage, 85.26% F1)"
```

But your experimental results show:
- Best target accuracy: 21.03% (FedAvg IID)
- Best source F1: 99.64% (centralized)
- Domain gap: 86.74 pp or 84.22 pp, not 11.23 pp

**Root cause:** Possible explanations:
1. Different experimental setup (different model? different data split? longer training?)
2. Paper was drafted before final experiments concluded
3. Results were cherry-picked or averaged across different methods

**Fix required:**
- Reconcile results table in main.tex with actual experimental numbers
- Either: (a) update paper to match experiments, or (b) re-run experiments that achieve 85.26% source + 74.03% target
- **This is a blocker** for publication

**Action:** Do not submit paper until this is resolved. You have excellent experimental results but they don't match the paper's claims.

---

#### **ISSUE #2: Poor Target Domain Performance** ❌ MAJOR

**Problem:**
Even with FL + KD + quantization, target accuracy is still 9-21%. This is poor for a practical system.

**Why this matters:**
- A random baseline (1/36 classes) would get 2.8%
- Your best result (21.03%) is only 18.23 pp above random
- In a real agricultural setting, 21% accuracy is not deployable

**Paper's framing:**
The paper presents this as acceptable ("validates edge deployment") but doesn't acknowledge the severity of the performance gap.

**Fix options:**
1. **Reframe as a domain adaptation problem**: The goal is not high target accuracy, but rather to show that FL + KD *preserves* accuracy under non-IID constraints better than alternatives
2. **Add domain adaptation techniques**: Fine-tune on a small labeled PlantDoc set, or use self-supervised learning on field images
3. **Be honest about limitations**: Acknowledge that 11.23 pp gap is large and requires additional techniques

**Recommendation:** Go with option 1 — reframe the paper around **trade-offs and mitigation strategies** rather than claiming high absolute accuracy.

---

#### **ISSUE #3: KD Benefits Are Unclear** ⚠️ MAJOR

**Problem:**
Knowledge distillation shows **inconsistent and sometimes negative effects**:

| Method | Without KD | With KD | Change |
|--------|-----------|---------|--------|
| FedAvg IID | 21.03% target acc | 17.86% | -3.17% ❌ |
| FedAvg non-IID | 19.44% target acc | 13.89% | -5.55% ❌ |
| FedProx non-IID | 17.86% target acc | 13.49% | -4.37% ❌ |

**Why is KD hurting?**
Possible reasons:
1. **Teacher is biased to source domain**: ViT trained on PlantVillage only, so it reinforces source-domain patterns
2. **KD hyperparameters (α=0.3, T=4) not tuned for this task**: Too much weight on soft targets
3. **Mismatch between teacher and student**: ViT is vision-specialized (attention), MobileNetV3 is conv-based (inductive bias mismatch)

**Fix required:**
- Ablation on KD hyperparameters (test α ∈ {0.1, 0.3, 0.5, 0.7, 0.9})
- Compare vs. student-only training (no teacher)
- Try domain-adaptive teacher (fine-tuned on both PlantVillage + some PlantDoc)
- Measure if adaptive KD (entropy-weighted) helps vs standard KD

**Current paper statement (Section 5, Discussion):**
"Adding KD reduces source accuracy (e.g., FedAvg non-IID: 92.04% → 85.18%), yet target F1 improves to 9.62% (vs. 12.43% without KD). This counter-intuitive result reflects that the teacher (ViT, trained on clean PlantVillage) provides a strong regularization signal..."

**Assessment:** This explanation is **weak**. If KD is reducing source accuracy by 7 pp but not improving target accuracy, then it's not working as intended. The paper should either:
- Show that KD *does* improve target (it doesn't for IID/some non-IID)
- Remove KD from headline results and present as a failed ablation

---

#### **ISSUE #4: Non-IID Simulation vs. Real-World** ⚠️ MODERATE

**Problem:**
The paper uses Dirichlet(α=0.1) to simulate non-IID data, but:
1. Only 10 clients (real farms: hundreds to thousands)
2. Clients have fixed, balanced partition sizes
3. No client churn, no stragglers, no network delays

**Paper's presentation:**
- Section 4.2 mentions non-IID setup but doesn't discuss limitations
- Results are presented as if they would generalize to real deployment

**What's missing:**
- Sensitivity analysis: how does performance degrade with 50 clients? 100?
- Stragglers: what if 20% of clients drop out mid-round?
- **Convergence plots**: How many rounds do you actually need? (This is missing!)

**Fix required:**
- Add Figure: "Convergence curves (accuracy vs. rounds)" — shows how many rounds needed for each method
- Add discussion: "Scalability to larger federated networks"
- Quantify dropout resilience: "With 10% client dropout per round, target accuracy degrades by X%"

---

#### **ISSUE #5: Missing Convergence Analysis** ❌ MAJOR

**Problem:**
The paper claims experiments ran for 15-20 rounds but doesn't show:
- How accuracy evolves per round
- Whether the model has converged or is still improving
- Whether more rounds would help or hurt

**Paper figures (Section 5):**
- Figure 3 shows convergence curves (good!)
- But **no figure** showing target accuracy vs. rounds (critical!)

**Why this matters:**
- If target accuracy plateaus at round 3, why run 15 rounds? (Communication waste)
- If target accuracy is still improving at round 15, why stop? (Incomplete experiments)

**Fix required:**
- Add two convergence figures:
  1. Source accuracy vs. rounds (for all methods)
  2. **Target accuracy vs. rounds** (this is missing and critical)
- Show when each method reaches best accuracy
- Discuss early stopping criterion

---

#### **ISSUE #6: Statistical Significance** ⚠️ MODERATE

**Problem:**
No error bars, confidence intervals, or significance tests.

**What's reported:**
- Single best accuracy per method
- No standard deviation across runs

**What should be reported:**
- Run experiments 3-5 times with different seeds
- Report mean ± std
- Statistical test (e.g., t-test) comparing methods

**Current state:**
- Seed=42 used for reproducibility
- But no cross-seed variance analysis

**Fix required:**
- Re-run top-3 methods with seeds [42, 123, 456, 789, 999]
- Report mean ± std in final table
- Add significance column (e.g., "★ p<0.05")

---

#### **ISSUE #7: Writing & Clarity Issues** ⚠️ MINOR TO MODERATE

**Specific problems:**

1. **Abstract claims are too strong**: 
   - "achieves 74.03% accuracy" — this doesn't match your experiments
   - "11.23 percentage-point domain gap" — this is smaller than what you observed (63-86 pp)

2. **Method section is vague on some details**:
   - "non-IID distribution simulated by assigning crop types" — but you use Dirichlet, not crop-type assignment
   - KD loss formula uses α but doesn't explain how you chose α=0.3

3. **Results section mixes accuracy and F1**:
   - Table 1 shows both accuracy and F1, but text mostly discusses accuracy
   - Should focus on F1 (more meaningful for imbalanced datasets)

4. **Discussion section is weak**:
   - Doesn't adequately address why KD hurts
   - Doesn't explain why target performance is so low
   - Doesn't propose concrete next steps for practitioners

---

### 3.3 Missing Elements

#### **Missing: Ablation Studies**
- ❌ No ablation on KD hyperparameters (α, T)
- ❌ No ablation on FedProx μ
- ❌ No comparison of ViT vs. smaller teacher models

#### **Missing: Qualitative Analysis**
- ❌ No confusion matrices on PlantDoc
- ❌ No error case analysis (what diseases does the model fail on?)
- ❌ No per-class performance breakdown

#### **Missing: Computational Analysis**
- ❌ No analysis of training cost per round (time, memory)
- ❌ No comparison of communication cost vs. accuracy trade-off
- ❌ No energy consumption estimates (important for battery-powered devices)

#### **Missing: Reproducibility Info**
- ❌ No code availability statement
- ❌ No pointers to exact checkpoint/model used for paper results
- ❌ No hyperparameter sensitivity analysis

---

## PART 4: RECOMMENDATIONS FOR PAPER IMPROVEMENT

### **Priority 1: CRITICAL (Fix before submission)**

1. **Resolve results mismatch**
   - [ ] Identify which experimental setup produced 85.26% source + 74.03% target
   - [ ] Re-run all experiments to ensure reproducibility
   - [ ] Update paper's results table to match actual findings
   - **Timeline:** 2-3 hours investigation + 1-2 hours verification

2. **Reframe target performance expectations**
   - [ ] Acknowledge that 21% target accuracy is low and explain why
   - [ ] Reframe as "federated learning enables privacy-preserving training under heterogeneous data"
   - [ ] Emphasize trade-offs (privacy vs. accuracy) rather than claiming high accuracy
   - **Timeline:** 1 hour of writing

3. **Add target-accuracy convergence curves**
   - [ ] Generate Figure: target accuracy vs. rounds for all 7 methods
   - [ ] Show which methods reach plateau and when
   - [ ] Discuss early stopping implications
   - **Timeline:** 30 mins (code already exists)

---

### **Priority 2: HIGH (Strongly recommended)**

4. **Clarify KD benefits and costs**
   - [ ] Add detailed ablation table: KD hyperparameters (α, T, adaptive vs. standard)
   - [ ] Explain why KD sometimes hurts
   - [ ] If KD is not beneficial, consider removing it from headline results
   - **Timeline:** 4-6 hours experiments + 1 hour writing

5. **Add statistical significance**
   - [ ] Re-run top-3 methods with 5 different seeds
   - [ ] Report mean ± std in final table
   - [ ] Add significance tests
   - **Timeline:** 2-4 hours (depending on GPU availability)

6. **Per-class performance analysis**
   - [ ] Generate confusion matrix for best method (FedAvg non-IID)
   - [ ] Identify which disease classes are hardest
   - [ ] Discuss class-specific domain gap
   - **Timeline:** 1-2 hours

---

### **Priority 3: MEDIUM (Nice to have)**

7. **Scalability analysis**
   - [ ] Test with 20, 50, 100 simulated clients
   - [ ] Show how communication cost scales
   - [ ] Quantify client dropout resilience
   - **Timeline:** 4-8 hours experiments

8. **Qualitative error analysis**
   - [ ] Sample 20-30 misclassified images from PlantDoc
   - [ ] Categorize errors (domain shift, class confusion, lighting, occlusion)
   - [ ] Show representative examples
   - **Timeline:** 2-3 hours

9. **Computational cost breakdown**
   - [ ] Training time per round per client
   - [ ] Aggregation overhead
   - [ ] Inference latency breakdown (pre/post-processing, model inference, post-processing)
   - **Timeline:** 1-2 hours

---

### **Priority 4: OPTIONAL (If aiming for top-tier venue)**

10. **Domain adaptation experiments**
    - [ ] Fine-tune student on 10% of PlantDoc
    - [ ] Compare: supervised fine-tuning vs. self-supervised pre-training vs. adversarial DA
    - [ ] Show how target accuracy improves
    - **Timeline:** 8-16 hours experiments

11. **Communication efficiency baseline**
    - [ ] Compare FedAvg vs. Top-K sparsity (10%, 50% gradient compression)
    - [ ] Show communication vs. accuracy trade-off curve
    - **Timeline:** 6-8 hours experiments

---

## PART 5: VENUE RECOMMENDATIONS

### **Suitable Venues (with revisions)**

| Venue | Tier | Fit | Why | Changes Needed |
|-------|------|-----|-----|-----------------|
| **IEEE IoT Journal** | Tier-1 | Excellent | Strong edge deployment focus | Add scalability, energy analysis |
| **Computers & Agriculture** | Tier-1 | Good | Application domain is strong | Add domain adaptation results |
| **IEEE TPAMI** | Tier-1 | Fair | Needs novel algorithmic contribution | Add significant KD/FL innovation |
| **IJCAI** | Top | Poor | Needs stronger algorithmic novelty | Would need domain adaptation, pruning |
| **ICML/NeurIPS** | Top | Poor | FL+KD alone is not novel enough | Would need theoretical analysis or strong empirical advance |

**Recommendation:** Target **IEEE IoT Journal** or **Computers & Agriculture** (1st) or **IEEE TPAMI** (2nd) after addressing Priority 1+2 items.

---

## PART 6: DETAILED RESULTS ANALYSIS

### 6.1 What Worked Well

| Finding | Significance | Action |
|---------|-------------|--------|
| Non-IID FL beats centralized on target (19.44% vs 17.46%) | High | Emphasize in paper — this is your main contribution |
| Real device benchmarking shows 14.47ms latency | High | Keep prominence — strong practical validation |
| Communication cost is manageable (<1GB for 15 rounds) | Medium | Good for rural deployment story |
| Quantization achieves 3.4× compression (6.2MB → 1.76MB) | Medium | Solid engineering, but not novel |
| Adaptive KD reduces gap vs. standard KD | Low | Good ablation, but impact is small (64.49 pp vs 63.63 pp) |

### 6.2 What Didn't Work

| Finding | Significance | Fix |
|---------|-------------|-----|
| KD reduces source accuracy by ~7 pp | High | Either: fix hyperparameters, use domain-adaptive teacher, or remove KD |
| Target accuracy remains low (<21%) | High | Add domain adaptation or frame as privacy-vs-accuracy trade-off |
| IID FL doesn't help target (21.03%) vs. Centralized (17.46%) | Medium | Discuss why FL helps some settings but not others |
| Local-only baseline competitive (18.21%) | Medium | Emphasize that federated approach enables privacy without sacrificing much accuracy |

---

## PART 7: CODEBASE QUALITY ASSESSMENT FOR PAPER

### Can Results Be Reproduced?

**Current state:** Mostly yes (8/10)

**Evidence:**
✅ Config-driven setup (config.yaml)
✅ Seed management (set_seeds())
✅ Timestamped results with metrics JSON
✅ CSV logging per round

**Gaps:**
❌ Exact model checkpoint used for paper is not identified
❌ Results directory structure is complex (6 experiment folders)
❌ Some analysis scripts are missing (e.g., domain_gap_analysis.json was generated but the script isn't clear)

**To improve reproducibility:**
- [ ] Add `REPRODUCTION.md` with exact commands to regenerate all paper results
- [ ] Tag the exact git commit used for paper experiments
- [ ] Publish trained model checkpoints (1.76 MB is small, can go on GitHub)

---

## PART 8: SUMMARY TABLE FOR QUICK REFERENCE

### Paper Quality Score: 6.5/10 (Before Revisions) → 8.0/10 (After Priority 1+2 Fixes)

| Dimension | Score | Status | 
|-----------|-------|--------|
| **Technical Soundness** | 7/10 | Good experiments, but results don't match claims |
| **Novelty** | 6/10 | FL + KD is incremental, but edge validation is good |
| **Clarity** | 7/10 | Well-written but some vague details |
| **Completeness** | 6/10 | Missing ablations, significance tests, convergence analysis |
| **Reproducibility** | 8/10 | Good code, but checkpoint/results tracking could improve |
| **Impact** | 6/10 | Limited due to low target accuracy, but good practical insights |

---

## FINAL RECOMMENDATIONS

### **Before Submission (2-3 weeks of work):**

**Week 1:**
- [ ] Resolve results mismatch (Priority 1.1)
- [ ] Reframe paper around trade-offs (Priority 1.2)
- [ ] Add convergence curves (Priority 1.3)

**Week 2:**
- [ ] Run KD ablations (Priority 4)
- [ ] Conduct statistical significance tests with 5 seeds (Priority 2.5)
- [ ] Generate per-class analysis (Priority 2.6)

**Week 3:**
- [ ] Revise paper text
- [ ] Add figures and tables
- [ ] Final proofread and submission

### **Bottom Line:**

Your **implementation is solid and your experiments are comprehensive**, but the **paper has critical issues** (especially results mismatch and KD ambiguity) that must be fixed before submission. With 2-3 weeks of targeted revisions, this can be a **strong IoT/Agriculture conference paper** (Tier-1 to Top-tier depending on improvements).

**The edge deployment aspect is your strongest contribution** — emphasize real device validation and privacy benefits more prominently in revisions.

---

**Questions for you:**
1. Can you identify how the paper's claimed results (85.26% source, 74.03% target) were generated?
2. Have you tried different KD hyperparameters (α, T)?
3. What's your target venue for submission?
4. Would you like to add domain adaptation as a follow-up experiment?

