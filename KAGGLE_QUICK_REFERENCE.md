# 🎯 QUICK REFERENCE: Kaggle Scripts

## 📍 Files Ready to Copy

All scripts are in `/home/raiyanjiyon/Projects/fed-edge-crop/`:

### **Account 2: Phase 1 Federated (10-11 hours GPU)**
- File: `KAGGLE_ACCOUNT2_PHASE1_CELL1.py` → Copy to Cell 1
- File: `KAGGLE_ACCOUNT2_PHASE1_CELL2.py` → Copy to Cell 2

### **Account 3: Phase 2 KD Ablation (1-2 hours GPU)**
- File: `KAGGLE_ACCOUNT3_PHASE2_CELL1.py` → Copy to Cell 1
- File: `KAGGLE_ACCOUNT3_PHASE2_CELL2.py` → Copy to Cell 2

### **Full Guide**
- File: `KAGGLE_COPY_PASTE_GUIDE.md` → Complete instructions with all code

---

## 🚀 Quick Steps

### **Account 2 (Phase 1)**
```bash
1. New Kaggle Notebook
2. Enable GPU
3. Cell 1: Copy KAGGLE_ACCOUNT2_PHASE1_CELL1.py
4. Cell 2: Copy KAGGLE_ACCOUNT2_PHASE1_CELL2.py
5. Wait 10-11 hours
6. Download: results/phase1_reproducibility/
```

### **Account 3 (Phase 2)**
```bash
1. New Kaggle Notebook
2. Enable GPU
3. Cell 1: Copy KAGGLE_ACCOUNT3_PHASE2_CELL1.py
4. Cell 2: Copy KAGGLE_ACCOUNT3_PHASE2_CELL2.py
5. Wait 1-2 hours
6. Download: results/phase2_kd_ablation/
```

---

## ✅ Expected Outputs

### **Account 2 Output**
```
results/phase1_reproducibility/
├── phase1_federated_results.json  (18 runs: 6 methods × 3 seeds)
├── fedavg_iid_nokd_TIMESTAMP/
├── fedavg_noniid_nokd_TIMESTAMP/
├── fedprox_noniid_nokd_TIMESTAMP/
├── fedavg_iid_kd_TIMESTAMP/
├── fedavg_noniid_kd_TIMESTAMP/
└── fedprox_noniid_kd_TIMESTAMP/
```

### **Account 3 Output**
```
results/phase2_kd_ablation/
├── phase2_ablation_results.json  (9 configs: α × τ combinations)
├── kd_ablation_1_TIMESTAMP/
├── kd_ablation_2_TIMESTAMP/
├── ... (9 total)
```

---

## 📥 After Downloading

1. Download from both accounts
2. Place in local machine:
   ```
   /home/raiyanjiyon/Projects/fed-edge-crop/results/
   ├── phase1_reproducibility/
   │   └── phase1_federated_results.json
   └── phase2_kd_ablation/
       └── phase2_ablation_results.json
   ```

3. Run local analysis (no GPU):
   ```bash
   python scripts/phase2_visualize_ablation.py
   python scripts/phase2_generate_latex_table.py
   python scripts/phase2_analysis.py
   python scripts/phase2_aggregate_results.py
   ```

---

## ⏱️ Timeline

```
Account 2 (Phase 1):  May 24 15:00 → May 24 01:00 (next day) [10-11 hours]
Account 3 (Phase 2):  May 24 15:00 → May 24 17:00 [1-2 hours]

Both complete ~same time or Phase 2 finishes first
```

---

## 🎨 Note: GitHub Repository URL

**IMPORTANT:** Replace `YOUR_REPO` in the scripts with your actual GitHub repo:
- If private: Provide GitHub token
- If public: Use as-is

Example:
```bash
# Change this:
git clone https://github.com/YOUR_REPO/fed-edge-crop.git

# To this:
git clone https://github.com/yourusername/fed-edge-crop.git
```

---

## 📞 Troubleshooting

| Issue | Solution |
|-------|----------|
| Git clone fails | Update GitHub URL in Cell 1 |
| pip install fails | Run again (network issue) |
| GPU out of memory | Reduce batch size in config/config.yaml |
| Interrupted at 12h | Results still save, can restart from checkpoint |
| Import errors | Wait for pip install to complete (Cell 1) |

---

## ✅ Success Checklist

- [ ] Account 2 Phase 1 finishes (18 runs done)
- [ ] Account 3 Phase 2 finishes (9 configs done)
- [ ] Downloaded both result folders
- [ ] Placed in local `/results/` directory
- [ ] Ran local analysis scripts
- [ ] Paper updated with figures & tables
