# Ablation Study Summary

> Metrics from `federated_log.csv` (best eval round). Source F1 requires `evaluate_model.py` on Kaggle GPU.

| Ablation | KD Temperature | Adaptive KD | Best Round | Target Acc (%) | Target F1 (%) | Source Acc (%) | Source F1 (%) | Rounds Completed | Eval Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KD Temperature T=2 | 2.0 | N/A | 9 | 10.79 | 6.74 | 88.53 | N/A | 15 | needs Kaggle eval |
| KD Temperature T=8 | 8.0 | N/A | 4 | 12.25 | 7.0 | 85.26 | N/A | 15 | needs Kaggle eval |
| KD Temperature T=16 | 16.0 | N/A | 4 | 12.47 | 6.97 | 84.99 | N/A | 13 | needs Kaggle eval |
| IID vs non-IID (non-IID) | 4.0 | N/A | 4 | 12.13 | 6.89 | 85.18 | N/A | 16 | needs Kaggle eval |
| Adaptive KD (T=4) | 4.0 | True | 9 | 16.07 | 10.49 | 93.48 | N/A | 16 | needs Kaggle eval |

## Notes
- Ablation 3 (T=16) stopped at round 13 — never reached a `val_every_n_rounds=5` eval checkpoint.
- Target Acc/F1 from training log are evaluated on PlantDoc test split at the best round.
- For full Source F1 and confusion matrices, run the Kaggle eval commands in `ablation_eval_commands.sh`.
