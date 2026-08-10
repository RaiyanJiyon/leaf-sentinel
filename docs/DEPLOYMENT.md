# Fed-EdgeCrop: Edge Device Deployment & Benchmarking Guide

> **Document Version:** 1.0 (August 2026)  
> **Status:** PRODUCTION READY  
> **Target Devices:** ARM64 Android Smartphones (e.g., Samsung Galaxy A31, Pixel, Galaxy S-series)  
> **Related Specifications:** [DESIGN.md](DESIGN.md) | [FEATURE.md](FEATURE.md)

---

## 1. Overview

Fed-EdgeCrop is optimized for resource-constrained edge devices using **INT8 Post-Training Quantization (PTQ)** and **TensorFlow Lite (TFLite)** with CPU XNNPACK delegation.

### Key Deployment Specifications

| Attribute | Specification |
|---|---|
| **Model Size** | **1.76 MB** (INT8 quantized student MobileNetV3-Small) |
| **Original Size** | **5.96 MB** (FP32 baseline model) |
| **Compression Ratio** | **3.4×** compression |
| **Inference Latency** | **14.5 ± 1.2 ms** per frame on Samsung Galaxy A31 |
| **Throughput** | **~69 FPS** (Real-time inference capability) |
| **RAM Footprint** | **~11 MB** peak runtime RAM usage |
| **Supported Delegate** | **XNNPACK** (4 threads CPU) / **NNAPI** (Hardware accelerated) |
| **Input Tensor** | `1 × 224 × 224 × 3` (RGB, Normalized ImageNet parameters) |
| **Output Tensor** | `1 × 36` (Class probability logit scores) |

---

## 2. Prerequisites

### Host Workstation Setup
- Linux / macOS / Windows with Android SDK Platform-Tools
- **ADB (Android Debug Bridge)** version 1.0.41+
- Python 3.9+ with `requirements-export.txt` dependencies

```bash
# Install ADB on Ubuntu / Debian
sudo apt update && sudo apt install -y adb

# Verify ADB installation
adb version
```

### Android Target Device Setup
1. **Enable Developer Options**: Navigate to `Settings -> About Phone -> Software Information` and tap `Build Number` 7 times.
2. **Enable USB Debugging**: Navigate to `Settings -> Developer Options` and enable `USB Debugging`.
3. **Connect Device**: Connect via USB and allow host computer RSA fingerprint authorization.
4. **Verify Connectivity**:
```bash
adb devices
```

---

## 3. Exporting Model to TensorFlow Lite

To export a PyTorch checkpoint (`.pt`) to an optimized INT8 TensorFlow Lite format (`.tflite`):

```bash
python -m deployment.export_tflite \
    --model_path results/fed_avg_nonIID_kd_seed42.pt \
    --output_dir deployment/models/ \
    --quantize int8 \
    --representative_dataset data/plantvillage_dataset/color
```

This pipeline executes:
1. **PyTorch -> ONNX Export**: Intermediate format conversion with fixed opset (v13).
2. **ONNX -> TensorFlow SavedModel**: Graph optimization and layout adjustment.
3. **TFLite INT8 Converter**: Post-training quantization using representative calibration images for optimal integer scaling factors.

---

## 4. On-Device Benchmarking via ADB

### Step 1: Push Model to Device
```bash
# Create working directory on Android device
adb shell mkdir -p /data/local/tmp/fed_edge_crop/

# Transfer TFLite model to device
adb push deployment/models/student_int8.tflite /data/local/tmp/fed_edge_crop/model.tflite
```

### Step 2: Push Benchmark Tool
Download official Android ARM64 TFLite `benchmark_model` binary and transfer to device:

```bash
# Make binary executable on device
adb push tools/benchmark_model /data/local/tmp/fed_edge_crop/benchmark_model
adb shell chmod +x /data/local/tmp/fed_edge_crop/benchmark_model
```

### Step 3: Run Benchmark Execution
```bash
# Execute 4-thread CPU benchmark with XNNPACK delegate
adb shell /data/local/tmp/fed_edge_crop/benchmark_model \
  --graph=/data/local/tmp/fed_edge_crop/model.tflite \
  --num_runs=100 \
  --warmup_runs=20 \
  --num_threads=4 \
  --use_xnnpack=true
```

---

## 5. Mobile App Integration (Kotlin Example)

Add the TFLite dependency to `app/build.gradle`:

```groovy
dependencies {
    implementation 'org.tensorflow:tensorflow-lite:2.12.0'
    implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'
}
```

Classifier implementation snippet:

```kotlin
package com.fededgecrop.detection

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.common.ops.NormalizeOp
import java.nio.channels.FileChannel
import java.io.FileInputStream

class PlantDiseaseClassifier(context: Context) {
    private val interpreter: Interpreter
    private val inputSize = 224
    private val numClasses = 36

    init {
        val model = loadModelFile(context, "model.tflite")
        val options = Interpreter.Options().apply {
            setNumThreads(4)
            setUseXNNPACK(true)
        }
        interpreter = Interpreter(model, options)
    }

    private fun loadModelFile(context: Context, filename: String) = 
        context.assets.openFd(filename).let { fd ->
            FileInputStream(fd.fileDescriptor).channel.map(
                FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
            )
        }

    fun classify(bitmap: Bitmap): FloatArray {
        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(inputSize, inputSize, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(floatArrayOf(0.485f, 0.456f, 0.406f), floatArrayOf(0.229f, 0.224f, 0.225f)))
            .build()

        var tensorImage = TensorImage.fromBitmap(bitmap)
        tensorImage = imageProcessor.process(tensorImage)

        val output = Array(1) { FloatArray(numClasses) }
        interpreter.run(tensorImage.buffer, output)
        return output[0]
    }
}
```

---

## 6. Real-Device Empirical Performance Summary (Samsung Galaxy A31)

| Configuration | Delegate / Threads | Latency (ms) | Throughput (FPS) | Data Throughput | Peak Memory |
|---|---|---|---|---|---|
| **Production Target (Recommended)** | 4-thread XNNPACK CPU | **14.47 ms** | **68.9 FPS** | 39.68 MB/s | **10.86 MB** |
| **Low-Power Mode** | 2-thread XNNPACK CPU | **18.12 ms** | **55.2 FPS** | 31.69 MB/s | **11.20 MB** |
| **Hardware Accelerator** | NNAPI Delegate | **18.89 ms** | **52.9 FPS** | 30.40 MB/s | **12.18 MB** |

---

## 7. Related Documentation

- [System Architecture (DESIGN.md)](DESIGN.md)
- [Requirements & Specifications (FEATURE.md)](FEATURE.md)
- [API Documentation](API_DOCUMENTATION.md)
- [Troubleshooting Guide](TROUBLESHOOTING.md)
