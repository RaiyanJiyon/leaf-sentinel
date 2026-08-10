# Fed-EdgeCrop: Troubleshooting & Support Guide

> **Document Version:** 1.0 (August 2026)  
> **Status:** ACTIVE MAINTENANCE  
> **Related Documents:** [DESIGN.md](DESIGN.md) | [DEPLOYMENT.md](DEPLOYMENT.md) | [API_DOCUMENTATION.md](API_DOCUMENTATION.md)

---

## 1. Frequently Encountered Issues

### Q1: PyTorch CUDA Out of Memory (OOM) Errors

**Symptom:**
```text
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 8.00 GiB total capacity...)
```

**Resolution:**
1. **Reduce Batch Size:** Update `config/config.yaml`:
   ```yaml
   dataset:
     batch_size: 16  # Reduce from 32 to 16 or 8
   ```
2. **Enable Gradient Accumulation:** Override via CLI:
   ```bash
   python -m core.federated_training --config config/config.yaml --dataset.batch_size 16
   ```
3. **Execute on CPU (Debugging mode):**
   ```bash
   python -m core.federated_training --config config/config.yaml --device cpu
   ```

---

### Q2: Dataset Path or Directory Structure Validation Fails

**Symptom:**
```text
FileNotFoundError: [Errno 2] No such file or directory: 'data/plantvillage_dataset/color'
```

**Resolution:**
1. Verify directory structure:
   ```text
   data/plantvillage_dataset/
   └── color/
       ├── Apple___Apple_scab/
       ├── Apple___Black_rot/
       └── ... (36 subdirectories)
   ```
2. Run validation check:
   ```bash
   python -c "from data.dataset_loaders import PlantVillageLoader; loader = PlantVillageLoader('data/plantvillage_dataset')"
   ```

---

### Q3: TFLite Quantization Conversion Errors

**Symptom:**
```text
ValueError: Failed to parse ONNX model or quantization scale factor is NaN
```

**Resolution:**
1. Ensure `requirements-export.txt` dependencies are installed:
   ```bash
   pip install -r requirements-export.txt
   ```
2. Re-run export script using explicit calibration images:
   ```bash
   python -m deployment.export_tflite \
       --model_path results/fed_avg_nonIID_kd_seed42.pt \
       --output_dir deployment/models/ \
       --quantize int8
   ```

---

### Q4: ADB On-Device Benchmarking Connectivity Failures

**Symptom:**
```text
adb: error: failed to get feature set: device 'XXXXX' unauthorized
```

**Resolution:**
1. Revoke USB Debugging authorizations on your Android device (`Settings -> Developer Options -> Revoke USB debugging authorizations`).
2. Reconnect USB cable and accept RSA key prompt on the phone screen.
3. Restart ADB server:
   ```bash
   adb kill-server
   adb start-server
   adb devices
   ```

---

## 2. Additional Support & Contact

* **GitHub Issues:** [Open a Github Issue](https://github.com/RaiyanJiyon/fed-edge-crop/issues)
* **Architecture Docs:** See [DESIGN.md](DESIGN.md)
* **Feature Specs:** See [FEATURE.md](FEATURE.md)
