# IEEE Internet of Things Journal - Manuscript Review
## Senior Reviewer Assessment

**Manuscript Title:** "Empirical Evaluation of Federated Edge Learning and Cross-Domain Generalization for Plant Disease Detection"

**Review Date:** December 30, 2024  
**Reviewer Role:** Senior IEEE IoT-J Reviewer (10+ years experience)  
**Review Type:** Pre-submission Assessment

---

## OVERALL RECOMMENDATION: **MAJOR REVISION REQUIRED**

**Current Rating: 5.5/10**

**Verdict:** This manuscript would likely receive a **MAJOR REVISION** decision rather than desk rejection, but it requires substantial improvements before acceptance. The work addresses a timely problem at the intersection of federated learning, edge computing, and agricultural IoT, but suffers from significant methodological limitations and presentation issues.

---
s
## DETAILED ASSESSMENT

### 1. ORIGINALITY & NOVELTY (Score: 6/10)

#### Strengths:
- ✅ **End-to-end integration** of FL + KD + quantization + real hardware validation is comprehensive
- ✅ **Negative finding** about KD degrading cross-domain performance is scientifically valuable
- ✅ Hardware profiling on actual mid-range device (Galaxy A31) rather than simulation
- ✅ Explicit handling of non-IID data with Dirichlet partitioning

#### Critical Weaknesses:
- ❌ **Limited technical novelty**: All components (FedAvg, FedProx, KD, INT8 quantization) are standard techniques
- ❌ **No novel algorithms**: The paper is purely empirical evaluation without proposing new methods
- ❌ **Comparison table (Table 1)** shows only 1-2 prior works combine these elements, but the incremental contribution is unclear
- ❌ The "negative finding" about KD is interesting but not surprising given the severe domain shift (71pp gap)

**Verdict:** The work is a solid empirical study but lacks algorithmic innovation expected for a top-tier IoT-J paper. This is acceptable for an empirical contribution but must be clearly framed as such.

---

### 2. TECHNICAL SOUNDNESS (Score: 4/10) ⚠️ **MAJOR CONCERNS**

#### Critical Flaws:

**A. Single-Seed Evaluation (FATAL FLAW)**
- ❌ **All main results (Table 2) are from seed=42 only**
- ❌ No confidence intervals, no error bars, no statistical power analysis
- ❌ The paper mentions "single-seed evaluation" but does not justify why
- ❌ Statistical significance tests (t-test, McNemar's) are performed on a **single seed**, which is methodologically incorrect
  - Paired t-test on n=2,670 images from **one model run** does not establish reproducibility
  - You need multiple independent trials (seeds) to compute paired statistics across runs

**Impact:** This is a desk-rejection-level flaw. IEEE IoT-J requires reproducible, statistically rigorous evaluation. You MUST run at least 3-5 seeds and report mean ± std.

**B. Missing Ablation Studies**
- ❌ KD hyperparameter ablation (Table 7) is single-seed and shows all KD variants degrade performance
  - Why not try different teacher architectures? (EfficientNet, ResNet instead of ViT)
  - Why not try target-domain teacher fine-tuning?
- ❌ No ablation on number of clients K (only K=10)
- ❌ No ablation on local epochs (fixed at 5)
- ❌ No comparison with FedProx μ values other than 0.01

**C. Domain Adaptation Gap**
- ✅ You correctly identify the 71pp domain gap as the main limitation
- ❌ But you don't attempt ANY domain adaptation techniques (UDA, DANN, etc.)
- ❌ The conclusion says "future work should explore UDA" — but this should be in the current paper
- ❌ At minimum, you should try simple techniques like:
  - Fine-tuning on a small labeled PlantDoc subset
  - Self-training / pseudo-labeling
  - Test-time adaptation
  - Data augmentation (CutMix, MixUp)

**D. Incomplete Quantization Evaluation**
- ❌ **Post-quantization accuracy NOT re-evaluated**: "Post-quantization task accuracy was not logged in the retained evaluation outputs" (page 6)
- ❌ This means you don't actually know if INT8 quantization preserves accuracy
- ❌ You report latency (14.47ms) and model size (1.76MB) but not the most important metric: accuracy after quantization

**E. Missing Baselines**
- ❌ No comparison with **FedBN** (Federated Batch Normalization), which is standard for domain shift in FL
- ❌ No comparison with **FedDF** (Federated Distillation via logits), which is the proper way to do KD in FL
- ❌ No comparison with **local training only** (each client trains independently) — you mention it in Section 5.6 but don't compare systematically

**F. Training Details Incomplete**
- ⚠️ "Per-round logs were retained only for FedAvg IID" (page 6) — this is poor experimental practice
- ⚠️ Figs. 4-5 (convergence curves) only show 2 configurations out of 7
- ⚠️ No analysis of client drift, no visualization of model divergence

**G. Teacher Model Deployment**
- ⚠️ ViT-Base (86M params) is impractical for edge clients
- ⚠️ You assume "farm gateway servers with GPU acceleration" (page 8) — this is a strong assumption not validated
- ⚠️ No analysis of teacher inference cost per client

---

### 3. EXPERIMENTAL RIGOR (Score: 5/10)

#### Strengths:
- ✅ Proper dataset splits (60/20/20)
- ✅ Class mapping between PlantVillage and PlantDoc is explicit (Table 8)
- ✅ Hardware validation on real device (not simulation)
- ✅ Communication cost analysis (Fig. 6, Table 4)

#### Weaknesses:
- ❌ **K=10 clients is too small** for realistic FL simulation (should be 50-100+)
- ❌ **No client dropout / partial participation** (100% participation every round is unrealistic)
- ❌ **No network simulation** (latency, bandwidth limits, packet loss)
- ❌ **No multi-device validation** (only Samsung Galaxy A31)
- ❌ **No comparison with cloud inference** (latency, cost, privacy trade-offs)
- ❌ **No energy/battery analysis** despite claiming "edge deployment"

---

### 4. WRITING & PRESENTATION (Score: 6/10)

#### Strengths:
- ✅ Generally clear structure following IEEE format
- ✅ Good use of tables and figures
- ✅ Comprehensive related work (Section 2)
- ✅ Honest about limitations (Section 6.5)

#### Weaknesses:

**A. Overly Defensive Language**
- ❌ "Note on data availability and provenance" (page 6) reads like an excuse for poor data management
- ❌ "post-quantization accuracy was not logged" — this should have been verified
- ❌ Multiple disclaimers about missing logs undermine confidence

**B. Inconsistent Notation**
- ⚠️ $\alpha_{\mathrm{Dir}}$ vs $\alpha$ (KD weight) is confusing
- ⚠️ Sometimes "pp" (percentage points), sometimes "%"
- ⚠️ "decimal MB" vs "MiB" is unnecessarily complex

**C. Figures Need Improvement**
- ⚠️ Fig. 3 (domain gap) is redundant with Table 2
- ⚠️ Fig. 4-5 (convergence) only show 2/7 configurations
- ⚠️ No visualization of client heterogeneity (class distribution per client)
- ⚠️ No confusion matrices shown

**D. Abstract Issues**
- ⚠️ Too detailed (mentions specific numbers like "14.47ms, 1.76MB") — save for results
- ⚠️ "Single-seed evaluation" should not be in the abstract (makes it sound weak)

**E. Title Issues**
- ⚠️ "Empirical Evaluation" is weak — sounds like a technical report, not a research contribution
- Suggested: "Federated Edge Learning for Plant Disease Detection: A Benchmark Study on Cross-Domain Generalization and Resource Efficiency"

---

### 5. REPRODUCIBILITY (Score: 7/10)

#### Strengths:
- ✅ **Excellent code repository** structure (README.md is comprehensive)
- ✅ Hyperparameters fully specified (Table 1)
- ✅ Datasets are public (Kaggle links provided)
- ✅ Class mapping documented (Table 8)

#### Weaknesses:
- ❌ **Code not publicly released yet** (GitHub links in README are placeholder)
- ❌ No Docker container or environment.yml for exact reproducibility
- ❌ No pre-trained model weights released
- ⚠️ "per-round logs were retained only for FedAvg IID" — this breaks reproducibility

---

### 6. SIGNIFICANCE & IMPACT (Score: 6/10)

#### Strengths:
- ✅ Addresses real problem (privacy + edge constraints in agriculture)
- ✅ Negative finding about KD is useful for community
- ✅ Hardware validation is valuable

#### Weaknesses:
- ❌ **Target accuracy of 12-19% is too low for practical deployment**
- ❌ No clear path to closing the 71pp domain gap
- ❌ No comparison with centralized cloud inference (privacy-accuracy trade-off)
- ❌ No real-world deployment or farmer user study

---

## SPECIFIC REQUIRED REVISIONS

### MANDATORY (must fix for acceptance):

1. **Run multi-seed experiments (minimum 5 seeds)** and report mean ± std for all metrics in Table 2
2. **Re-evaluate post-quantization accuracy** on both PlantVillage and PlantDoc
3. **Add FedBN and FedDF baselines** to Table 2
4. **Add domain adaptation experiments** (at minimum: simple fine-tuning on 10% labeled PlantDoc data)
5. **Fix statistical significance testing** to use paired t-test across seeds (not across images in one seed)
6. **Add convergence curves for all 7 configurations** (or explain why logs are missing)
7. **Validate on 2-3 additional Android devices** (not just Galaxy A31)
8. **Add ablation on K ∈ {10, 20, 50}** clients

### HIGHLY RECOMMENDED:

9. Add energy/battery consumption analysis
10. Add client dropout simulation (partial participation)
11. Try lighter teacher architectures (EfficientNet-B0, MobileNetV2)
12. Add confusion matrix visualization
13. Add per-class performance breakdown (not just macro-F1)
14. Compare with centralized cloud baseline (latency, cost, privacy)
15. Release code and pre-trained models on GitHub

### MINOR:

16. Revise abstract to remove "single-seed" and specific numbers
17. Consider stronger title
18. Remove defensive language about missing logs
19. Add error bars to all figures
20. Unify notation (α_Dir → α_D, standardize pp vs %)

---

## SECTION-BY-SECTION COMMENTS

### Abstract
- Too detailed, mentions "14.47ms, 1.76MB" — save numbers for results
- "single-seed evaluation" is a red flag — remove from abstract
- Overly long (12 lines) — IEEE IoT-J recommends 10 lines max

### Introduction
- ✅ Well-motivated, clear research gap
- ⚠️ Contributions list mentions "empirical negative finding" — this is scientifically valid but frame it more positively
- ❌ No mention of **why** you chose PlantVillage → PlantDoc (justify dataset choice)

### Related Work
- ✅ Comprehensive, well-structured
- ⚠️ Table 1 comparison is good but only 4 prior works — expand to 8-10
- ❌ Missing discussion of FedBN, FedDF, and other FL+domain adaptation works

### Method
- ✅ Clear description of FL setup
- ❌ **Figure 1 (IoT architecture)** is too simplistic — add more detail on client-server communication
- ⚠️ "cross-silo FL system model" assumption (GPU at client) is very strong — needs justification
- ❌ No pseudocode for FedAvg/FedProx — add Algorithm 1 and 2

### Results
- ❌ **Table 2 (main results)** is single-seed only — MUST be multi-seed
- ⚠️ Figs 4-5 only show 2/7 configs — either add all or remove
- ✅ Per-client accuracy (Fig 7) is interesting
- ❌ No confusion matrix, no per-class breakdown

### Edge Deployment
- ✅ Latency results (Table 5) are well-presented
- ❌ **Post-quantization accuracy NOT verified** — this is a critical omission
- ⚠️ Only one device (Galaxy A31) — need 2-3 more for generalizability

### Discussion
- ✅ Honest about limitations
- ❌ Too much about "why we didn't do X" — either do it or be more concise
- ⚠️ Statistical significance discussion (Section 6.2) is flawed because it's single-seed

### Conclusion
- ✅ Summarizes findings clearly
- ❌ Future work is too extensive — suggests the paper is incomplete

---

## BIBLIOGRAPHY ASSESSMENT

**Bibliography Quality: 7/10**

#### Strengths:
- ✅ 50+ references, mostly recent (2015-2024)
- ✅ Mix of conferences (ICML, NeurIPS, ICCV) and journals (IEEE IoT-J, Computers and Electronics in Agriculture)
- ✅ Proper IEEE citation format

#### Issues:
- ⚠️ Several Kaggle URLs (`ref:plantvillage_kaggle`) — these are acceptable but not ideal
- ⚠️ GitHub URLs for XNNPACK/NNAPI — consider citing official papers instead
- ⚠️ Missing key FL+domain adaptation works:
  - FedBN (Li et al., 2021)
  - FedDG (Liu et al., 2021)
  - FedSR (Nguyen et al., 2022)

---

## COMPARISON WITH IEEE IoT-J STANDARDS

### Typical Acceptance Criteria:
1. **Novelty**: New algorithms/architectures OR comprehensive empirical insights
   - **Your paper**: Empirical only → acceptable if rigorous
2. **Rigor**: Multi-seed, proper baselines, ablations
   - **Your paper**: Single-seed, missing baselines → **FAIL**
3. **Impact**: Practical deployment or strong theoretical insights
   - **Your paper**: Low target accuracy (12-19%) limits impact
4. **Reproducibility**: Code, data, hyperparameters
   - **Your paper**: Good (once code is released)

### Likely Review Scores (if submitted as-is):

| Criterion | Score (1-5) | Weight | Weighted |
|-----------|-------------|--------|----------|
| Novelty | 3 | 25% | 0.75 |
| Technical Quality | 2 | 35% | 0.70 |
| Clarity | 3 | 15% | 0.45 |
| Reproducibility | 4 | 15% | 0.60 |
| Impact | 3 | 10% | 0.30 |
| **TOTAL** | | | **2.80/5.0** |

**Interpretation:**
- **1.0-2.0**: Reject
- **2.5-3.0**: Major Revision (likely your outcome)
- **3.5-4.0**: Minor Revision
- **4.5-5.0**: Accept

---

## LIKELIHOOD OF OUTCOMES

If you submit this version **as-is**:
- ❌ **Desk Rejection**: 20% (due to single-seed evaluation)
- ⚠️ **Major Revision**: 60% (most likely outcome)
- ✅ **Minor Revision**: 15%
- ✅ **Accept**: 5%

If you implement **mandatory revisions**:
- ❌ **Desk Rejection**: 5%
- ⚠️ **Major Revision**: 20%
- ✅ **Minor Revision**: 60%
- ✅ **Accept**: 15%

---

## RECOMMENDED ACTION PLAN

### Phase 1: Critical Fixes (2-4 weeks)
1. ✅ Run 5-seed experiments for all 7 configurations (Table 2)
2. ✅ Re-evaluate post-quantization accuracy
3. ✅ Implement FedBN baseline
4. ✅ Add simple domain adaptation (fine-tune on 10% PlantDoc)
5. ✅ Fix statistical significance tests

### Phase 2: Strengthening (2-3 weeks)
6. ✅ Add FedDF baseline
7. ✅ Ablate K ∈ {10, 20, 50} clients
8. ✅ Validate on 2 more Android devices
9. ✅ Add convergence curves for all configs
10. ✅ Add confusion matrices

### Phase 3: Polish (1 week)
11. ✅ Revise abstract and title
12. ✅ Add error bars to all figures
13. ✅ Remove defensive language
14. ✅ Release code on GitHub
15. ✅ Proofread for typos

**Total estimated time: 5-8 weeks**

---

## ALTERNATIVE VENUES (if IEEE IoT-J rejects)

If you receive a rejection, consider:

### Tier 1 (similar prestige):
- **IEEE Transactions on Mobile Computing** (better fit for edge computing)
- **ACM Transactions on Sensor Networks** (IoT focus)
- **IEEE Transactions on Industrial Informatics** (agriculture + industry 4.0)

### Tier 2 (faster acceptance):
- **Computers and Electronics in Agriculture** (domain-specific, good fit)
- **Smart Agricultural Technology** (new journal, easier acceptance)
- **IEEE Access** (open access, less selective)

### Conferences (for faster dissemination):
- **ICLR 2025** (Feb deadline) — FL track
- **ICML 2025** (Feb deadline) — if you add more ML novelty
- **IoTDI 2025** (IoT conference) — systems focus

---

## FINAL VERDICT

### Current State: **5.5/10 — MAJOR REVISION REQUIRED**

**Strengths:**
- Addresses important problem (privacy + edge + agriculture)
- Comprehensive end-to-end system (FL + KD + quantization + hardware)
- Honest about negative findings (KD degradation)
- Good code repository and reproducibility materials
- Hardware validation on real device

**Fatal Flaws:**
1. ❌ **Single-seed evaluation** (must run 5+ seeds)
2. ❌ **Post-quantization accuracy not verified**
3. ❌ **Missing key baselines (FedBN, FedDF)**
4. ❌ **No domain adaptation experiments**
5. ❌ **Target accuracy too low (12-19%) for practical use**

**Recommendation:**
- **DO NOT SUBMIT YET** — you will likely get desk rejection or harsh major revision
- **Invest 6-8 weeks** to fix critical issues above
- **Reframe as a benchmark/empirical study** (not algorithmic contribution)
- **Consider splitting into 2 papers:**
  1. FL + KD benchmark (current focus)
  2. Domain adaptation for plant disease (future work)

### After revisions, expected rating: **7.5-8.0/10 — MINOR REVISION or ACCEPT**

---

## PERSONAL REVIEWER COMMENTS

As a senior reviewer, I appreciate:
- Your honesty about limitations
- Comprehensive code repository
- Real hardware validation

However, I'm concerned about:
- Lack of statistical rigor (single seed)
- Missing obvious baselines (FedBN)
- Low target accuracy limiting practical impact

**My advice:** This is a solid MS thesis or workshop paper in its current form. For IEEE IoT-J, you need to invest 2 more months to bring it to publication quality. The good news: you have a strong foundation and clear path forward.

**Good luck with your revisions!**

---

## QUESTIONS FOR AUTHORS

1. Why did you only run single-seed experiments? (Computational cost? Time constraints?)
2. Have you tried ANY domain adaptation techniques? (Even simple fine-tuning?)
3. Why did you not verify post-quantization accuracy? (Oversight or technical issue?)
4. Can you release the code and models publicly? (This would significantly strengthen the paper)
5. Have you considered splitting this into 2 papers? (FL+KD benchmark + domain adaptation)

---

**Review Completed:** December 30, 2024  
**Reviewer Recommendation:** **MAJOR REVISION** (not desk rejection, but needs significant work)  
**Estimated Revision Time:** 6-8 weeks  
**Re-submission Target:** March 2025

---

## RATING BREAKDOWN

| Category | Score | Max | Comments |
|----------|-------|-----|----------|
| **1. Originality** | 6 | 10 | Empirical study, no novel algorithms |
| **2. Technical Quality** | 4 | 10 | Single-seed fatal flaw, missing baselines |
| **3. Experimental Rigor** | 5 | 10 | K=10 too small, no multi-device validation |
| **4. Writing & Clarity** | 6 | 10 | Good structure, overly defensive language |
| **5. Reproducibility** | 7 | 10 | Good (code + hyperparameters) |
| **6. Significance** | 6 | 10 | Low target accuracy limits impact |
| **7. Related Work** | 7 | 10 | Comprehensive but missing FedBN/FedDF |
| **8. Figures & Tables** | 6 | 10 | Good but missing error bars, confusion matrix |
| **9. Limitations** | 8 | 10 | Honest and thorough |
| **10. References** | 7 | 10 | Good coverage, some missing citations |
| | | | |
| **OVERALL** | **5.5** | **10** | **MAJOR REVISION REQUIRED** |

---

**Confidence in Review:** 95% (High)  
**Expertise Level:** Senior Reviewer (10+ years, 50+ reviews in FL/IoT/Edge Computing)

