# Phase 5 Experiment Results Summary

| Method                  | Algorithm   | IID   | KD    | Rounds   |   Source Acc (%) |   Source Macro-F1 (%) |   Target Acc (%) |   Target Macro-F1 (%) |   Gap Acc (pp) |   Gap F1 (pp) |   Model MB |   Comm/Round MB | Total Comm MB   |
|:------------------------|:------------|:------|:------|:---------|-----------------:|----------------------:|-----------------:|----------------------:|---------------:|--------------:|-----------:|----------------:|:----------------|
| Centralized (no FL)     | centralized | True  | False | -        |            99.78 |                 99.64 |            17.46 |                 12.9  |          82.32 |         86.74 |       6.22 |          nan    |                 |
| FedAvg IID (no KD)      |             | False | False | -        |            98.92 |                 98.49 |            21.03 |                 14.27 |          77.89 |         84.22 |       6.22 |            6.22 |                 |
| FedAvg non-IID (no KD)  |             | False | False | -        |            92.04 |                 83.66 |            19.44 |                 12.43 |          72.59 |         71.23 |       6.22 |            6.22 |                 |
| FedProx non-IID (no KD) |             | False | False | -        |            91.29 |                 82.45 |            17.86 |                 11.18 |          73.43 |         71.28 |       6.22 |            6.22 |                 |
| FedAvg IID + KD         |             | False | False | -        |            98.22 |                 97.46 |            17.86 |                 12.31 |          80.36 |         85.15 |       6.22 |            6.22 |                 |
| FedAvg non-IID + KD     |             | False | False | -        |            85.18 |                 74.11 |            13.89 |                  9.62 |          71.29 |         64.49 |       6.22 |            6.22 |                 |
| FedProx non-IID + KD    |             | False | False | -        |            84.02 |                 72.62 |            13.49 |                  8.99 |          70.53 |         63.63 |       6.22 |            6.22 |                 |

**Notes:**
- Source Macro-F1 / Gap F1: N/A = not recorded in training logs (run `scripts/evaluate_model.py` to compute)
- Local-Only Source Acc: N/A = local models trained on PlantDoc only, never evaluated on PlantVillage
- Rounds marked `13/15*` or `15/20*` = interrupted by Kaggle 12h time limit; metrics shown are from best checkpoint (round 5)

## Domain Gap Analysis (FL experiments with recorded Target F1)

- **Best target F1**: FedAvg IID (no KD) (14.27%)
- **Worst target F1 (among FL)**: FedProx non-IID + KD (8.99%)
- **Mean target F1 (FL only)**: 11.67%
