#!/usr/bin/env bash
# evaluate_model.py commands for all 5 ablation checkpoints
# Run on Kaggle GPU (requires full PlantVillage + PlantDoc datasets)
# Outputs will be written to results/ablation/ablation N/eval_full/
#
# Usage:
#   On Kaggle:  REPO=/kaggle/working/fed-edge-crop bash results/ablation/ablation_eval_commands.sh
#   Locally:    bash results/ablation/ablation_eval_commands.sh

set -e

REPO="${REPO:-$(pwd)}"
echo "Using REPO=$REPO"

# KD Temperature T=2
python "$REPO/scripts/evaluate_model.py" \
    --checkpoint "$REPO/results/ablation/ablation 1/ablation_kd_T2_2026-05-16_16-52-14/checkpoints/best_model.pt" \
    --config "$REPO/config/config.yaml" \
    --output "$REPO/results/ablation/ablation 1/eval_full"

# KD Temperature T=8
python "$REPO/scripts/evaluate_model.py" \
    --checkpoint "$REPO/results/ablation/ablation 2/ablation_kd_T8_2026-05-16_16-53-24/checkpoints/best_model.pt" \
    --config "$REPO/config/config.yaml" \
    --output "$REPO/results/ablation/ablation 2/eval_full"

# KD Temperature T=16
python "$REPO/scripts/evaluate_model.py" \
    --checkpoint "$REPO/results/ablation/ablation 3/ablation_kd_T16_2026-05-16_16-52-31/checkpoints/best_model.pt" \
    --config "$REPO/config/config.yaml" \
    --output "$REPO/results/ablation/ablation 3/eval_full"

# IID vs non-IID (non-IID)
python "$REPO/scripts/evaluate_model.py" \
    --checkpoint "$REPO/results/ablation/ablation 4/ablation_iid_vs_noniid_2026-05-16_16-53-46/checkpoints/best_model.pt" \
    --config "$REPO/config/config.yaml" \
    --output "$REPO/results/ablation/ablation 4/eval_full"

# Adaptive KD (T=4)
python "$REPO/scripts/evaluate_model.py" \
    --checkpoint "$REPO/results/ablation/ablation 5/ablation_adaptive_kd_2026-05-16_16-53-04/checkpoints/best_model.pt" \
    --config "$REPO/config/config.yaml" \
    --output "$REPO/results/ablation/ablation 5/eval_full"
