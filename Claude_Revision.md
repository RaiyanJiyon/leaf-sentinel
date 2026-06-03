# Expert Review: IEEE Internet of Things Journal

**Manuscript:** *Federated Learning and Knowledge Distillation for Plant Disease Detection on Edge Devices*

---

## Publication Recommendation: **Major Revision**

---

## Summary Assessment

The paper addresses a genuinely relevant problem — privacy-preserving, edge-deployable plant disease detection — and combines FL, KD, and quantization in a single pipeline with real hardware validation. These are commendable qualities. However, the work suffers from significant methodological weaknesses, questionable claims, shallow baselines, and presentation issues that collectively prevent acceptance in its current form. The most damaging issue is that the target-domain accuracy figures (~18%) are too low to constitute a practically useful system, and the paper does not adequately confront this.

---

## 1. Major Technical and Methodological Concerns

### 1.1 Target Domain Performance is Insufficient for Practical Utility

The headline result — 18.81% target accuracy and 12.20% macro-F1 on PlantDoc — is far below any threshold of agricultural practical utility. While the authors frame this honestly as a "domain gap challenge," they do not sufficiently interrogate *why* their approach fails so severely, nor do they attempt any lightweight remediation (e.g., even 5–10 unlabeled target samples for calibration). A paper proposing a framework for "precision agriculture IoT" cannot rest on a system that fails ~82% of the time in field conditions. This is the single most critical weakness. The authors must either demonstrate a meaningful improvement pathway or substantially reframe the paper's contribution as a diagnostic benchmark rather than a deployable framework.

### 1.2 Knowledge Distillation Design is Flawed — and the Framing is Misleading

The paper presents KD integration as a *contribution*, yet the results consistently show KD degrades performance. This is not merely a "finding" — it reflects a fundamental design error: using a ViT-Base teacher fine-tuned exclusively on PlantVillage to supervise a student that must generalize to PlantDoc is predictably harmful. The soft labels from the teacher encode source-domain biases, and the paper's own ablation (Table V) confirms no hyperparameter setting recovers this. The authors acknowledge this but offer it as a contribution ("we show KD hurts"). This is insufficient. A proper contribution would be to either (a) propose a corrective mechanism, or (b) conduct a rigorous theoretical analysis of *why* this failure mode occurs. Presenting a broken component as a design contribution is a framing problem that must be corrected.

### 1.3 The ViT Teacher is Architecturally Mismatched for Federated Distillation

Running ViT-Base locally on each of 10 IoT edge clients during training is computationally implausible for the stated deployment context (mid-range smartphones, field tablets). The Samsung Galaxy A31 with a Helio P35 cannot run ViT-Base inference efficiently during local training epochs. The paper never measures or discusses the training-time overhead of deploying the teacher on client nodes. This is not a minor omission — it undermines the practical validity of the entire KD pipeline. The paper must report teacher inference latency during local training, or clarify that the teacher runs server-side and explain how teacher logits are communicated without violating privacy guarantees (which itself introduces a new problem).

### 1.4 Non-IID Simulation is Oversimplified

Partitioning crop types so each client holds ~50% of global classes is a relatively mild non-IID scenario. Real agricultural deployments have far more extreme skew — a tomato farm may have zero grape disease samples. The paper should compare against established non-IID benchmarks (e.g., Dirichlet distribution with α ∈ {0.1, 0.5, 1.0}) to demonstrate robustness. The current partitioning artificially inflates FL performance relative to realistic conditions.

### 1.5 Only 10 Clients — Scalability is Entirely Undemonstrated

The paper targets IoT deployments, which inherently involve many heterogeneous nodes with partial participation. Training with exactly 10 clients where all participate in every round is not representative of any real agricultural IoT scenario. The paper acknowledges this in limitations but then proposes scaling to K∈{20, 50} as *future work*, which is insufficient. At minimum, experiments at K=20 and K=50 with partial participation (e.g., 30% client sampling per round) should be included in the current paper.

### 1.6 Statistical Analysis is Underpowered

Results are reported over only **3 seeds**. For IEEE IoT publication standards, 3 seeds is insufficient to establish reliable confidence intervals, particularly given the relatively high standard deviations observed (e.g., ±1.23% macro-F1 for the best FL method). The authors should run at minimum 5 seeds, and ideally report bootstrapped confidence intervals rather than raw ±std. Furthermore, the McNemar's test and Student's t-test are applied to compare prediction distributions from "preliminary runs" — it is unclear whether these are the same 3 seeds or separate runs, which must be clarified.

---

## 2. Methodological and Experimental Gaps

### 2.1 No Ablation on the Federated Training Pipeline Itself

The paper ablates KD hyperparameters (Table V) but provides no ablation on core FL components: number of local epochs (E), proximal coefficient (µ), learning rate, or communication rounds. FedProx underperforms FedAvg non-IID on the target domain — this is a notable and unexplained result. The authors attribute FedAvg's superiority to data heterogeneity acting as an implicit regularizer but provide no mechanistic evidence (e.g., gradient diversity analysis, representation similarity analysis).

### 2.2 Absence of Intermediate Domain Adaptation Baselines

The paper jumps from "no adaptation" to "future work will investigate federated domain adaptation" without attempting any of the simplest adaptation strategies. At minimum, the following should be tested as baselines: (a) batch normalization statistics adaptation using unlabeled target images, (b) histogram equalization or simple color jitter augmentation to simulate field conditions during training, and (c) temperature scaling on the source-trained model for calibration. These are trivially implementable and would substantially strengthen the paper's claim that the domain gap is hard to bridge.

### 2.3 PlantDoc Class Mapping is Under-Specified

The paper states that 8 PlantVillage classes with no PlantDoc counterpart are excluded, and 28 PlantDoc classes are mapped to the overlapping PlantVillage subset. This mapping is never provided. Given that PlantVillage has 36 classes and PlantDoc has 28, the specific mapping, any ambiguous assignments, and resulting class balance are critical for reproducibility. This mapping must be provided in full, either in the paper or as supplementary material.

### 2.4 Edge Deployment Validated on Only One Device

Hardware generalization is claimed but validated solely on the Galaxy A31 (Helio P35). The paper recommends profiling on "target hardware" but does not do so across device families. At minimum, results on one Snapdragon-based device and one device with a dedicated NPU (e.g., Pixel 6a or Xiaomi with MediaTek Dimensity) should be included to make the XNNPACK vs. NNAPI conclusion generalizable.

### 2.5 Energy Consumption Not Reported

For IoT deployability, battery draw is as important as latency. The paper reports 14.47 ms inference at 69 FPS but provides no power consumption measurements. A continuous 69 FPS inference rate on a mobile device has very different implications for battery life than periodic inference (e.g., once per 30 seconds). This metric is essential for the IoT deployment claim.

---

## 3. Presentation and Clarity Issues

### 3.1 Table II Contains a Duplication Error

Table II presents results in two separate sub-tables — one with ±std and one without — covering what appear to be the same experiments. The second sub-table values (e.g., Target F1 = 0.1290 for Centralized vs. 12.90% in the first sub-table) are consistent but redundant. This duplication is confusing and wastes space. One unified table with proper formatting should replace both.

### 3.2 Figure 2 and Table II are Redundant

Figure 2 ("Experiment Results Summary") is a bar chart that visualizes the same data already presented in Table II. Given page constraints in IEEE journals, one of these should be removed. The figure provides no additional insight beyond the table.

### 3.3 The "Local-Only" Oracle Column Pollutes Figures

Figures 2, 3, 6, and 9 reference a "local-only" or target-domain oracle entry but repeatedly disclaim it as "not a valid FL baseline." If it is not a valid comparison point, it should not appear in the primary result figures — it creates confusion and occupies space. Move it to a discussion paragraph or supplementary section.

### 3.4 Section V.B Domain Gap Analysis Contains Incorrect Claim

Section V.B states: "The introduction of knowledge distillation further condenses the domain gap, though primarily by reducing source-domain overfitting rather than dramatically boosting absolute target accuracy." This is misleading. KD does not "condense the domain gap" in any positive sense — it reduces source accuracy more than it reduces the source-target difference. The gap in absolute terms (source F1 minus target F1) is slightly smaller under KD only because source performance collapses, not because target performance improves. This must be rewritten to avoid the impression that KD is beneficial in any dimension.

### 3.5 Contributions Are Not All Novel

The paper lists five contributions, but contributions 3 (INT8 quantization + TFLite export) and 4 (XNNPACK vs. NNAPI benchmarking) are largely engineering exercises that replicate existing TensorFlow Lite documentation. Quantizing MobileNetV3 to INT8 and benchmarking on a smartphone is not a research contribution at the level expected by IEEE IoT. These should be repositioned as implementation details rather than listed as primary contributions.

### 3.6 Related Work Omits Key Recent References

The related work does not cite or compare against several directly relevant recent papers on federated domain adaptation for vision tasks (e.g., FedDG by Liu et al., NeurIPS 2021; SCAFFOLD by Karimireddy et al., ICML 2020 for non-IID convergence). The omission of SCAFFOLD is particularly notable given the paper's focus on non-IID divergence. The related work section requires a more thorough survey of the 2022–2025 literature.

### 3.7 Algorithm 1 (Appendix A) is Trivially Standard

The FedAvg pseudocode in Appendix A adds nothing beyond what is in McMahan et al. [10], which is already cited. If the paper uses a standard algorithm unchanged, there is no need to reproduce it. The appendix space would be better used for the class mapping table (see §2.3 above).

---

## 4. Minor Issues

- **Abstract** states "14.47 ms inference latency at 69 FPS" — these two figures are mathematically consistent (1/0.01447 ≈ 69), but reporting both is redundant in the abstract. Report one.
- **Section III.B** introduces the KD loss function (Eq. 2) but does not define the KL divergence direction (i.e., KL(pt ∥ ps) vs. KL(ps ∥ pt)), which affects the optimization behavior.
- **Figure 7** has only two data points (ViT Teacher and INT8 Quantized) and is presented as a scatter plot labeled "Source Accuracy vs Model Size for all methods." All FL/centralized methods cluster at x=5.96 MB, making this figure nearly uninformative. It should be removed or replaced with a Pareto-front visualization including the full accuracy-size-latency trade-off space.
- The paper uses "pp" (percentage points) inconsistently — sometimes it appears and sometimes percentage differences are stated without this clarification.
- Grammar and phrasing in several sentences in Section V.D is overly dramatic ("catastrophically worsens," "starkly reveals," "60+ percentage-point accuracy cliff") for an IEEE technical paper. Language should be precise and measured.

---

## Summary of Required Revisions

| Priority | Issue |
|---|---|
| **Critical** | Address insufficient target-domain performance with at least one remediation experiment |
| **Critical** | Resolve the computational implausibility of running ViT-Base on IoT edge clients during training |
| **Critical** | Reframe KD contribution honestly — present it as a negative result, not a design contribution |
| **High** | Increase seeds to ≥5; clarify statistical test methodology |
| **High** | Provide full PlantDoc-to-PlantVillage class mapping |
| **High** | Add experiments at K=20/50 with partial client participation |
| **High** | Report energy/power consumption for IoT deployability claim |
| **High** | Fix misleading claim in Section V.B about KD "condensing" the domain gap |
| **Medium** | Remove redundant Table II sub-table and Figure 2; consolidate |
| **Medium** | Add SCAFFOLD and FedDG to related work; update literature survey to 2025 |
| **Medium** | Validate on at least one additional device (Snapdragon-based) |
| **Low** | Fix Figure 7; remove trivial Appendix A pseudocode; standardize "pp" usage |

---

The core ideas in this paper are worth pursuing, and the empirical honesty about KD failure is appreciated. However, the gap between the paper's framing ("end-to-end IoT framework for plant disease detection") and its actual results (18% field accuracy) must be addressed directly, not deferred to future work. A substantially revised version addressing the critical and high-priority items above would be appropriate for reconsideration.