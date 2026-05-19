# Ablation Study Summary (Full Kaggle Eval)

| Ablation | KD Temperature | Adaptive KD | Source Acc (%) | Source F1 (%) | Target Acc (%) | Target F1 (%) | Domain Gap Acc | Domain Gap F1 | Eval Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KD Temperature T=2 | 2.0 | False | 84.52 | 73.62 | 13.49 | 9.35 | 71.03 | 64.27 | eval_full done |
| KD Temperature T=8 | 8.0 | False | 85.26 | 74.03 | 13.49 | 9.32 | 71.77 | 64.71 | eval_full done |
| KD Temperature T=16 | 16.0 | False | 84.99 | 73.58 | 13.89 | 9.48 | 71.1 | 64.1 | eval_full done |
| IID vs non-IID (non-IID) | 4.0 | False | 85.18 | 74.11 | 13.89 | 9.62 | 71.29 | 64.49 | eval_full done |
| Adaptive KD (T=4) | 4.0 | True | 91.2 | 82.3 | 17.46 | 12.32 | 73.74 | 69.98 | eval_full done |