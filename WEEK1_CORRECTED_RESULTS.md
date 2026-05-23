# CORRECTED RESULTS TABLE FOR PAPER

**Date:** May 22, 2026  
**Investigation:** Resolved results mismatch  
**Status:** Ready for paper revision

---

## KEY FINDING 🔍

**Paper's claimed numbers were MISLABELED:**
- Paper said: "85.26% source, 74.03% target"  
- Reality: These are FedAvg non-IID + KD's **SOURCE** metrics (not target)
  - Source Acc: 85.18% ✓ matches
  - Source F1: 74.11% ✓ matches  
  - Target F1: 9.62% (not 74.03%)
  - **Domain gap:** 63.63 pp (not 11.23 pp)

---

## CORRECTED RESULTS TABLE

| Method | Algorithm | IID | KD | Rounds | Source Acc (%) | Source F1 (%) | Target Acc (%) | Target F1 (%) | Gap (pp) |
|--------|-----------|-----|----|----|---|---|---|---|---|
| Centralized (no FL) | — | — | — | 100 | 99.78 | 99.64 | 17.46 | 12.90 | 86.74 |
| **FedAvg IID (no KD)** ⭐ | FedAvg | ✓ | ✗ | 15 | 98.92 | 98.49 | **21.03** | **14.27** | 84.22 |
| FedAvg non-IID (no KD) | FedAvg | ✗ | ✗ | 10 | 92.04 | 83.66 | 19.44 | 12.43 | 71.23 |
| FedProx non-IID (no KD) | FedProx | ✗ | ✗ | 15 | 91.29 | 82.45 | 17.86 | 11.18 | 71.28 |
| FedAvg IID + KD | FedAvg | ✓ | ✓ | 15 | 98.22 | 97.46 | 17.86 | 12.31 | 85.15 |
| FedAvg non-IID + KD (was paper's focus) | FedAvg | ✗ | ✓ | 13 | 85.18 | 74.11 | 13.89 | 9.62 | 64.49 |
| FedProx non-IID + KD | FedProx | ✗ | ✓ | 15 | 84.02 | 72.62 | 13.49 | 8.99 | 63.63 |

---

## KEY INSIGHTS FOR REVISED PAPER

### What Actually Works Best ✅

1. **FedAvg IID (no KD)** achieves best target performance: **21.03% accuracy**
   - Only 3.57 pp worse than centralized on target domain
   - Suggests IID federated learning can match centralized training

2. **Non-IID FL helps slightly**: FedAvg non-IID 19.44% vs Centralized 17.46%
   - Data heterogeneity may help generalization
   - But KD hurts more than it helps (-5.55 pp when combined)

3. **Edge deployment is excellent**: 14.47ms latency, 1.76MB model
   - This is your strongest contribution!
   - Keep this prominent in paper

### What Didn't Work ❌

- **Knowledge Distillation**: Reduces target accuracy in ALL combinations
  - Non-IID + KD: -5.55 pp vs non-IID alone
  - IID + KD: -3.17 pp vs IID alone
  - Paper's hypothesis that KD improves generalization is not supported

- **FedProx over FedAvg**: No significant improvement
  - FedProx non-IID + KD: 13.49% target (worse than FedAvg variants)

---

## RECOMMENDED ABSTRACT REVISION

### Current (Incorrect) ❌

```
"Extensive evaluation on the PlantDoc target domain demonstrates 74.03% accuracy 
with an 11.23 percentage-point domain gap."
```

### Revised (Correct) ✅

```
"Extensive evaluation on the PlantDoc target domain demonstrates that federated 
learning with non-IID data can achieve 19.44% target accuracy, comparable to 
centralized training (17.46%), while preserving privacy. The domain gap remains 
significant (71.23 pp on macro-F1), but federated learning achieves 14.47ms 
inference latency on mid-range edge devices (Samsung Galaxy A31) with a compact 
1.76MB model, demonstrating practical feasibility for privacy-sensitive 
agricultural applications."
```

---

## HONEST FRAMING FOR PAPER

### Problem With Current Framing:
- Claims high accuracy (74%) when actual target is 19-21%
- Claims small domain gap (11 pp) when actual gap is 63-86 pp
- Highlights KD when it actually hurts performance

### Better Framing:
✅ **Privacy-preserving training with manageable accuracy trade-off**  
✅ **Real-time inference on edge devices**  
✅ **Non-IID FL analysis under domain shift**  
✅ **Communication efficiency for rural deployment**  

---

## WEEK 1 COMPLETION CHECKLIST

- [x] Investigated results mismatch (FOUND!)
- [x] Generated convergence curves
- [x] Created corrected results table
- [ ] Update main.tex abstract
- [ ] Update main.tex Table 1 results
- [ ] Update main.tex Discussion section
- [ ] Verify all claims match experimental data

**Time spent so far:** ~1.5 hours  
**Time remaining for Week 1:** ~8.5-13.5 hours for statistical tests & ablations
