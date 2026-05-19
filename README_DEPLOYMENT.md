# Fed-EdgeCrop: Edge Deployment Guide

Deploying the `MobileNetV3-Small` student model (6.2 MB, 1.6M parameters) as a
TFLite model on Android devices. Trained via federated learning on PlantVillage
(36 crop disease classes).

---

## Model Overview

| Format | Size | Kaggle CPU (median) |
|---|---|---|
| PyTorch FP32 | 6.2 MB | 10.9 ms |
| ONNX FP32 | 6.2 MB | — |
| TFLite FP32 | 6.2 MB | 1.9 ms |
| TFLite INT8 | ~2 MB (after Step 4 fix)* | ~1 ms (estimated) |

*The current `student_int8.tflite` is the same size as FP32 — INT8 quantization
failed due to missing calibration data during `onnx2tf` conversion. Re-run
Step 4 (`export_and_benchmark.py` on Kaggle with full dataset) to produce the
correct INT8 model.

- **Input tensor:** `(1, 224, 224, 3)` — float32, NHWC, ImageNet-normalised
- **Output tensor:** `(1, 36)` — raw logits, 36 PlantVillage disease classes
- **Best checkpoint:** `results/experiment-2/fedavg_noniid_nokd_2026-05-08_05-54-39/checkpoints/best_model.pt`
  (FedAvg non-IID, no KD — highest target F1: 10.36%)

---

## Prerequisites

### Local machine

- Python 3.10+ with `tflite-runtime` or `tensorflow`:
  ```bash
  pip install tflite-runtime   # lightweight — recommended
  # OR
  pip install tensorflow
  ```
- ADB (Android Debug Bridge) — part of [Android SDK Platform Tools](https://developer.android.com/tools/releases/platform-tools):
  ```bash
  sudo apt install adb                      # Ubuntu / Debian
  brew install android-platform-tools       # macOS
  ```
- [`benchmark_model`](https://github.com/tensorflow/tensorflow/releases/tag/v2.12.0)
  binary for `arm64-v8a` (Galaxy A31 ABI)

### Android device

- Android 10+ (API level 29+)
- USB debugging enabled: **Settings → Developer options → USB debugging**
- Accept the RSA fingerprint prompt on first `adb` connection

---

## Export Model Files

Run on Kaggle (requires full PlantVillage dataset for INT8 calibration):

```bash
source venv/bin/activate
python scripts/export_and_benchmark.py \
    --checkpoint results/experiment-2/fedavg_noniid_nokd_2026-05-08_05-54-39/checkpoints/best_model.pt \
    --config config/config.yaml \
    --output results/fed_edge_crop_exported_models_v2/ \
    --benchmark cpu
```

Expected output:

```
results/fed_edge_crop_exported_models_v2/
├── student_fp32.tflite      # ~6.2 MB
├── student_int8.tflite      # ~2 MB (after INT8 fix)
├── student_fp32.onnx
└── benchmark_report.json
```

---

## Push to Android Device (ADB)

```bash
# 1. Verify device is detected
adb devices
# Expected: <serial>  device

# 2. Create working directory on device
adb shell mkdir -p /data/local/tmp/fed_edge_crop

# 3. Push TFLite models
adb push results/fed_edge_crop_exported_models_v2/student_fp32.tflite \
          /data/local/tmp/fed_edge_crop/student_fp32.tflite

adb push results/fed_edge_crop_exported_models_v2/student_int8.tflite \
          /data/local/tmp/fed_edge_crop/student_int8.tflite
```

---

## Run Benchmark

### Via ADB (`benchmark_model` binary)

```bash
# Push benchmark binary
adb push benchmark_model /data/local/tmp/benchmark_model
adb shell chmod +x /data/local/tmp/benchmark_model

# Benchmark FP32
adb shell /data/local/tmp/benchmark_model \
    --graph=/data/local/tmp/fed_edge_crop/student_fp32.tflite \
    --num_threads=4 \
    --num_runs=50

# Benchmark INT8 with XNNPACK delegate (Android 10+)
adb shell /data/local/tmp/benchmark_model \
    --graph=/data/local/tmp/fed_edge_crop/student_int8.tflite \
    --num_threads=4 \
    --use_xnnpack=true \
    --num_runs=50
```

### Via Python wrapper (CPU-only, no device required)

```bash
python -c "
from deployment.edge_benchmarking import CPUBenchmark
from pathlib import Path

result = CPUBenchmark.benchmark(
    Path('results/fed_edge_crop_exported_models_v2/student_int8.tflite'),
    num_runs=50
)
print(f'Median: {result[\"median_ms\"]:.1f} ms  |  FPS: {result[\"fps\"]:.0f}')
"
```

---

## Python Inference

For server-side or edge Python deployments (Raspberry Pi, Jetson Nano, etc.):

```python
from deployment.inference import TFLiteInferenceRunner
from data.class_mapping import PLANTVILLAGE_CLASSES

runner = TFLiteInferenceRunner(
    model_path="results/fed_edge_crop_exported_models_v2/student_int8.tflite",
    num_threads=4,
    class_names=PLANTVILLAGE_CLASSES,
)

predictions = runner.predict_image("leaf.jpg", top_k=3)
# Returns: [{'class_index': 29, 'class_name': 'Tomato___Late_blight', 'confidence': 0.87}, ...]

for p in predictions:
    print(f"{p['class_name']}: {p['confidence']:.2%}")
```

---

## Android App Integration

### Gradle dependency

```gradle
dependencies {
    implementation 'org.tensorflow:tensorflow-lite:2.12.0'
    // Optional: GPU / NNAPI acceleration
    implementation 'org.tensorflow:tensorflow-lite-gpu:2.12.0'
}
```

### Preprocessing

The model expects **ImageNet normalisation** applied to each pixel:

```
pixel_norm = (pixel_uint8 / 255.0 − mean) / std
mean = [0.485, 0.456, 0.406]   (R, G, B)
std  = [0.229, 0.224, 0.225]
```

Input layout: **NHWC** — `(batch=1, height=224, width=224, channels=3)`.

### Java

```java
import org.tensorflow.lite.Interpreter;

// --- Load model from assets ---
private MappedByteBuffer loadModelFromAssets(Context context, String fileName)
        throws IOException {
    AssetFileDescriptor fd = context.getAssets().openFd(fileName);
    try (FileInputStream fis = new FileInputStream(fd.getFileDescriptor())) {
        return fis.getChannel().map(
            FileChannel.MapMode.READ_ONLY,
            fd.getStartOffset(),
            fd.getDeclaredLength()
        );
    }
}

Interpreter.Options options = new Interpreter.Options().setNumThreads(4);
Interpreter interpreter = new Interpreter(
    loadModelFromAssets(context, "student_int8.tflite"), options);

// --- Preprocess 224×224 Bitmap ---
float[] MEAN = {0.485f, 0.456f, 0.406f};
float[] STD  = {0.229f, 0.224f, 0.225f};

Bitmap resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true);
float[][][][] input = new float[1][224][224][3];

for (int y = 0; y < 224; y++) {
    for (int x = 0; x < 224; x++) {
        int pixel = resized.getPixel(x, y);
        input[0][y][x][0] = (Color.red(pixel)   / 255.0f - MEAN[0]) / STD[0];
        input[0][y][x][1] = (Color.green(pixel) / 255.0f - MEAN[1]) / STD[1];
        input[0][y][x][2] = (Color.blue(pixel)  / 255.0f - MEAN[2]) / STD[2];
    }
}

// --- Run inference ---
float[][] output = new float[1][36];   // 36 PlantVillage classes
interpreter.run(input, output);

// --- Get top-1 prediction ---
int topClass = 0;
for (int i = 1; i < 36; i++) {
    if (output[0][i] > output[0][topClass]) topClass = i;
}
// CLASS_NAMES[topClass] → e.g. "Tomato___Late_blight"
```

### Kotlin

```kotlin
import org.tensorflow.lite.Interpreter
import android.graphics.Bitmap
import android.graphics.Color

val interpreter = Interpreter(
    loadModelFromAssets(context, "student_int8.tflite"),
    Interpreter.Options().setNumThreads(4)
)

val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
val std  = floatArrayOf(0.229f, 0.224f, 0.225f)

val resized = Bitmap.createScaledBitmap(bitmap, 224, 224, true)
val inputBuffer = FloatArray(1 * 224 * 224 * 3)
var idx = 0
for (y in 0 until 224) {
    for (x in 0 until 224) {
        val pixel = resized.getPixel(x, y)
        inputBuffer[idx++] = (Color.red(pixel)   / 255f - mean[0]) / std[0]
        inputBuffer[idx++] = (Color.green(pixel) / 255f - mean[1]) / std[1]
        inputBuffer[idx++] = (Color.blue(pixel)  / 255f - mean[2]) / std[2]
    }
}

val output = Array(1) { FloatArray(36) }
interpreter.run(inputBuffer.let {
    // reshape to [1, 224, 224, 3]
    val buf = java.nio.ByteBuffer.allocateDirect(it.size * 4).order(java.nio.ByteOrder.nativeOrder())
    it.forEach { v -> buf.putFloat(v) }
    buf.rewind()
    buf
}, output)

val topClass = output[0].indices.maxByOrNull { output[0][it] } ?: 0
// CLASS_NAMES[topClass] → disease label string
```

Copy `data/class_mapping.py::PLANTVILLAGE_CLASSES` to a `class_names.json` asset
for label lookup in the Android app:

```bash
python -c "
import json
from data.class_mapping import PLANTVILLAGE_CLASSES
with open('class_names.json', 'w') as f:
    json.dump(PLANTVILLAGE_CLASSES, f, indent=2)
print(f'Wrote {len(PLANTVILLAGE_CLASSES)} class names')
"
```

---

## Expected Latency

Measured on **Kaggle T4 CPU** (x86-64) and estimated for **Samsung Galaxy A31**
(Exynos 850, ARM Cortex-A55 cores):

| Format | Size | Kaggle CPU (median) | Galaxy A31 (estimated) |
|---|---|---|---|
| TFLite FP32 | 6.2 MB | **1.9 ms** | 80–120 ms |
| TFLite INT8* | ~2 MB | ~1 ms (est.) | **40–70 ms** |
| PyTorch FP32 | 6.2 MB | 10.9 ms | — |

*INT8 re-export with calibration required (Step 4). Current INT8 file is
effectively FP32 (size identical: 6.2 MB).

> The Galaxy A31 estimate is based on published MobileNetV3-Small benchmarks on
> Cortex-A55 with XNNPACK. Run the ADB `benchmark_model` command above for
> device-specific measurements.

---

## Troubleshooting

### `adb: device not found` or `unauthorized`
Enable **USB debugging** on the device and accept the RSA key prompt. If the
device still shows `unauthorized`, run `adb kill-server && adb start-server` and
reconnect.

### TFLite INT8 model is the same size as FP32 (6.2 MB)
The INT8 model was exported without a representative calibration dataset — the
`onnx2tf` conversion fell back to FP32. Re-run Step 4:
```bash
python scripts/export_and_benchmark.py \
    --checkpoint results/experiment-2/.../checkpoints/best_model.pt \
    --config config/config.yaml \
    --output results/fed_edge_crop_exported_models_v2/ \
    --benchmark cpu
```

### `ImportError: No module named 'tflite_runtime'`
```bash
pip install tflite-runtime   # lightweight, no full TF needed
# OR
pip install tensorflow
```

### Poor accuracy on field images (~12%)
Expected for cross-domain inference. The model was trained on PlantVillage
(controlled lab photos). Cross-domain accuracy on PlantDoc (field photos) is
~15% for the best FL method (FedAvg non-IID, Exp 2). For production, fine-tune
on target-domain data or use domain-adaptive training.

### NNAPI delegate crashes on older Android (<10)
Disable NNAPI in `Interpreter.Options`: `options.setUseNNAPI(false)`. Fall back
to CPU with XNNPACK (`setNumThreads(4)`).

### Out-of-memory on low-RAM devices (<2 GB)
Use the INT8 model (~2 MB peak inference RAM ~15 MB vs ~50 MB FP32). Set
`setNumThreads(2)` to reduce parallelism overhead.
