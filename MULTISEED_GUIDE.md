# Multi-Seed Experiments & Table II Update Guide

## Status: Setup Complete ✅

The multi-seed experiment runner has been created at `scripts/run_multiseed_experiments.py`.

## Quick Start: Run Multi-Seed Experiments

```bash
cd /home/raiyanjiyon/Projects/fed-edge-crop
source venv/bin/activate

# Run all 7 configurations with 3 seeds (21 total runs)
# Estimated time: 2-4 hours on CPU
python scripts/run_multiseed_experiments.py \
    --config config/config.yaml \
    --seeds 42 123 456 \
    --output results/multiseed_results.csv
```

## What It Does

1. **Runs 21 experiments**: 7 configurations × 3 seeds {42, 123, 456}
2. **Collects metrics** per run:
   - Target F1 (domain gap)
   - Target Accuracy
   - Source F1
   - Source Accuracy
3. **Computes statistics**: mean ± std for each configuration
4. **Outputs CSV**: `results/multiseed_results.csv` with mean ± std values
5. **Saves raw data**: `results/multiseed_raw_results.json`

## Expected Output Format

CSV will have columns:
```
Method,Target F1 (mean),Target F1 (std),Target Acc (mean),Target Acc (std),Source F1 (mean),Source F1 (std),Source Acc (mean),Source Acc (std)
FedAvg IID (no KD),0.1427,0.0034,0.2103,0.0087,...
FedAvg non-IID (no KD),0.1243,0.0056,0.1944,0.0123,...
...
```

## Next Steps After Running (Task 8-9):

1. **Parse results** from `multiseed_results.csv`
2. **Update Table II** in `paper/main.tex`:
   - Replace single values with mean ± std format
   - e.g., "12.43%" → "12.43 ± 0.56%"
3. **Add to paper abstract** if variance is small (indicates robust results)

## Running in Background (Recommended)

Since this takes 2-4 hours, run in background:

```bash
# Terminal 1: Start background process
nohup python scripts/run_multiseed_experiments.py \
    --config config/config.yaml \
    --seeds 42 123 456 \
    --output results/multiseed_results.csv > results/multiseed.log 2>&1 &

# Terminal 2: Monitor progress
tail -f results/multiseed.log
```

## Troubleshooting

If a run fails:
- Check the log: `tail -100 results/multiseed.log`
- Individual run results saved in: `results/multiseed_runs/`
- Raw results (partial) saved to `results/multiseed_raw_results.json`
- Can resume by analyzing raw JSON

## Alternative: Faster Testing

Run with fewer rounds for testing:

```bash
python scripts/run_multiseed_experiments.py \
    --config config/config.yaml \
    --seeds 42 123 456 \
    --num_rounds 20 \
    --output results/multiseed_results_test.csv
```

This would run in ~30 minutes total.
