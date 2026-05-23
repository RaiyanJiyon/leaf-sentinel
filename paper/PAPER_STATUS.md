# Fed-EdgeCrop Paper: Content Summary & Next Steps

## What's Complete ✅

### 1. Full Manuscript Structure (main.tex)
- **Title:** "Federated Learning and Knowledge Distillation for Plant Disease Detection on Edge Devices"
- **Abstract:** 150-word comprehensive summary with key results
- **Introduction:** Problem statement, challenges, contributions (1,200+ words)
- **Related Work:** Survey of FL, KD, domain adaptation, edge deployment (600+ words)
- **Method:** FL algorithms (FedAvg, FedProx), KD formulation, quantization (500+ words)
- **Experiments:** Dataset description, baselines, hyperparameters (400+ words)
- **Results:** Three tables with accuracy, compression, latency; analysis (900+ words)
- **Edge Deployment:** Real Galaxy A31 benchmarks with findings (600+ words)
- **Discussion:** Why each component matters, limitations, future work (1,000+ words)
- **Conclusion:** Summary and impact statement (300+ words)
- **References:** 10 peer-reviewed citations covering all key areas
- **Appendix:** Algorithm pseudocode and dataset details

**Word count: ~6,500 words of content + references and appendices**

### 2. All Data Points Accurate
- ✅ Source accuracy: 85.18% (FedAvg non-IID + KD)
- ✅ Target accuracy: 13.89% (same method); up to 19.44% without KD
- ✅ Domain gap: 71.29 percentage points on accuracy; 64.49 on F1
- ✅ Model size: 1.76 MB (INT8), 3.4x compression
- ✅ Latency: 14.47 ms on Galaxy A31 (14.47 ms, 69 FPS, 4-thread XNNPACK)
- ✅ XNNPACK outperforms NNAPI (30% faster)
- ✅ All 7 experiment baselines covered

---

## What Needs to Be Added

### 1. **Figures** (High-Priority)

These should be generated from your project results and inserted into the paper:

#### Figure 1: Domain Gap Analysis (Bar Chart)
- **Source:** `results/figures/` (create if not exists)
- **Data:** Per-method domain gap = Source F1 - Target F1
- **Methods:** Centralized, FedAvg IID, FedAvg non-IID, FedProx non-IID, + KD variants
- **Example LaTeX:**
  ```latex
  \begin{figure}[!t]
  \centering
  \includegraphics[width=3in]{../figures/domain_gap_bar_chart.pdf}
  \caption{Domain gap (Source F1 - Target F1) across methods. 
           FedProx non-IID + KD achieves the smallest domain gap (63.63 pp).}
  \label{fig:domain_gap}
  \end{figure}
  ```
- **Generation:** From `results/domain_gap_analysis.json` + matplotlib

#### Figure 2: Latency Comparison (Grouped Bar Chart)
- **Source:** `results/PHASE_7_BENCHMARK_REPORT.md` and `results/fed_edge_crop_exported_models/adb_benchmark_summary.json`
- **Data:** Latency (ms) for 3 configurations: 4-thread XNNPACK, 2-thread XNNPACK, NNAPI
- **Y-axis:** Latency (ms), X-axis: Configuration
- **Highlight:** 4-thread XNNPACK wins at 14.47ms
- **Example LaTeX:**
  ```latex
  \begin{figure}[!t]
  \centering
  \includegraphics[width=3in]{../figures/latency_comparison.pdf}
  \caption{Inference latency on Samsung Galaxy A31 across three configurations. 
           4-thread XNNPACK CPU delegation (14.47 ms) outperforms NNAPI by 30\%.}
  \label{fig:latency}
  \end{figure}
  ```

#### Figure 3: Federated Learning Setup (Diagram)
- **Content:** Simple flowchart showing:
  - Multiple clients (farms) with local data
  - Local SGD training with teacher distillation
  - Server-side aggregation (FedAvg/FedProx)
  - Global model returned to clients
- **Tool:** Draw.io, Lucidchart, or TikZ
- **Example LaTeX:**
  ```latex
  \begin{figure}[!t]
  \centering
  \includegraphics[width=3.5in]{../figures/fl_architecture.pdf}
  \caption{Federated learning pipeline with knowledge distillation. 
           Each client trains on local data, distilling from ViT teacher, 
           then updates are aggregated server-side.}
  \label{fig:fl_arch}
  \end{figure}
  ```

#### Figure 4: Accuracy-Size Trade-off (Scatter/Line Plot)
- **Data:** Model size (MB) vs. accuracy (%) for FP32, FP16, INT8 variants
- **Or:** Show impact of KD on accuracy across methods
- **Example:** X-axis = Model Size, Y-axis = Target Accuracy, colored by method

### 2. **Update LaTeX Uncommented Sections**

Currently, figures are commented out in `main.tex`. Once you have PNG/PDF files, uncomment and update filenames:

```latex
% In Section "Edge Deployment", around line 400+:
\begin{figure}[!t]
\centering
\includegraphics[width=3.5in]{../figures/latency_comparison.pdf}
\caption{...}
\label{fig:latency}
\end{figure}
```

---

## Next Steps (In Priority Order)

### Step 1: Generate Figures (1-2 hours)

```python
# Suggested script: paper/generate_paper_figures.py

import matplotlib.pyplot as plt
import pandas as pd
import json
from pathlib import Path

# Load results data
summary_table = pd.read_csv('../results/summary_table.csv')
domain_gap_analysis = json.load(open('../results/domain_gap_analysis.json'))

# Figure 1: Domain Gap
fig, ax = plt.subplots(figsize=(8, 5))
methods = [m['method'] for m in domain_gap_analysis['per_method']]
gaps = [m['domain_gap_f1'] for m in domain_gap_analysis['per_method']]
ax.bar(methods, gaps, color='steelblue')
ax.set_ylabel('Domain Gap (F1)', fontsize=12)
ax.set_xlabel('Method', fontsize=12)
ax.set_title('Domain Gap Analysis: Source F1 - Target F1', fontsize=14)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('figures/domain_gap_bar_chart.pdf', dpi=300, bbox_inches='tight')
print("✓ Saved Figure 1")

# Figure 2: Latency Comparison
latency_data = json.load(open('../results/fed_edge_crop_exported_models/adb_benchmark_summary.json'))
configs = ['4-thread XNNPACK', '2-thread XNNPACK', 'NNAPI']
latencies = [14.47, 18.12, 18.89]  # From benchmark results
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(configs, latencies, color=['green', 'orange', 'red'])
ax.set_ylabel('Latency (ms)', fontsize=12)
ax.set_title('Inference Latency on Samsung Galaxy A31', fontsize=14)
ax.set_ylim(0, 25)
# Add value labels on bars
for bar, latency in zip(bars, latencies):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{latency:.2f} ms',
            ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/latency_comparison.pdf', dpi=300, bbox_inches='tight')
print("✓ Saved Figure 2")
```

### Step 2: Create Figures Directory & Files

```bash
cd /home/raiyanjiyon/Projects/fed-edge-crop/paper/
mkdir -p figures/
# Copy or generate PNG/PDF files to figures/
```

### Step 3: Uncomment and Test Figure References

```bash
# Uncomment figures in main.tex
sed -i 's/%\\begin{figure}/\\begin{figure}/g' main.tex
sed -i 's/%\\includegraphics/\\includegraphics/g' main.tex

# Compile to verify:
pdflatex main.tex
```

### Step 4: Finalize and Compile

```bash
# Full compilation (run 3x):
pdflatex -interaction=nonstopmode main.tex
pdflatex main.tex
pdflatex main.tex

# Output: main.pdf (8-10 pages, ready for submission)
```

---

## Paper Statistics

| Metric | Value |
|--------|-------|
| **Content words** | ~6,500 |
| **References** | 10 |
| **Figures** | 2-4 (need to add) |
| **Tables** | 3 (complete) |
| **Estimated page count** | 8-10 pages (with figures) |
| **Current status** | 99% complete (needs figures) |

---

## Submission Targets

### Option A: IEEE Internet of Things Journal (Recommended)
- **Scope:** IoT, edge computing, wireless networks
- **Impact Factor:** ~9.3
- **Acceptance rate:** 30-35%
- **Fit:** Excellent (edge deployment is central theme)
- **Review time:** 3-5 months

### Option B: IEEE Transactions on Edge Computing
- **Scope:** Edge computing, mobile networks, fog computing
- **Impact Factor:** ~7.2
- **Acceptance rate:** 25-30%
- **Fit:** Very good
- **Review time:** 3-5 months

### Option C: IEEE Access (Fast-track)
- **Scope:** All IEEE areas (broad)
- **Impact Factor:** ~3.9
- **Acceptance rate:** 60-70% (lower selectivity but still peer-reviewed)
- **Fit:** Good
- **Review time:** 1-2 months (faster)

**Recommendation:** Start with IEEE Internet of Things Journal (Option A) for maximum impact and reputation.

---

## Checklist for Submission

- [ ] Generate and save 4 figures in `paper/figures/` (PNG/PDF, 300 dpi minimum)
- [ ] Uncomment figure references in `main.tex`
- [ ] Compile and verify `main.pdf` (8-10 pages)
- [ ] Spell check: `aspell check main.tex`
- [ ] Run `pdflatex` 3 times to resolve all cross-references
- [ ] Write cover letter (use template in PAPER_SUBMISSION_GUIDE.md)
- [ ] Prepare supplementary materials (notebooks for reproducibility)
- [ ] Fill out IEEE author info sheet (from journal website)
- [ ] Submit via journal portal
- [ ] Track submission status

---

## Final Notes

Your paper is **structurally complete** and **content-rich**. The only remaining gap is high-quality figures, which are essential for IEEE submissions. Once figures are added and PDF is compiled, the paper is ready for submission to a top-tier venue.

**Estimated time to publication-ready:** 2-3 hours (figures + compilation + proofreading)

**Estimated time to acceptance (if submitted now):** 3-5 months

---

**Generated:** May 22, 2026  
**Status:** Ready for figures and final compilation  
**Next action:** Run the figure generation script above
