# Fed-EdgeCrop: Federated Learning for Plant Disease Detection on Edge Devices

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive system for privacy-preserving plant disease detection combining **federated learning** and **knowledge distillation** to enable real-time inference on resource-constrained edge devices.

**Key Achievement:** 1.76 MB quantized model achieving ~14.5 ms latency (69 FPS) on Samsung Galaxy A31 while learning from decentralized data without sharing raw images.

---

<a id="quick-links"></a>
## 🎯 Quick Links

### Section Navigation
- [Features](#features)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Testing](#testing)
- [Edge Deployment](#edge-device-deployment)
- [Citation](#citation)
- [License](#license)
- [Contributing](#contributing)
- [Troubleshooting](#troubleshooting)

### 📖 Full Documentation Suite (`docs/`)
- 📋 **Project Planning:** [`docs/PLANNING.md`](docs/PLANNING.md)
- 🎯 **Feature Specification:** [`docs/FEATURE.md`](docs/FEATURE.md)
- 🏗️ **Architecture & Design:** [`docs/DESIGN.md`](docs/DESIGN.md)
- 📱 **Edge Deployment Guide:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- 🔌 **API & Module Reference:** [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md)
- 📊 **Empirical Experimental Results:** [`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md)
- 🤝 **Contribution Guidelines:** [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md)
- 🐛 **Troubleshooting & Support:** [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
- 📄 **Project License:** [`LICENSE`](LICENSE)

---

<a id="features"></a>
## ✨ Features

### Federated Learning Pipeline
- **FedAvg** and **FedProx** aggregation strategies for non-IID data
- Configurable client sampling and communication rounds
- Support for both IID and non-IID data distributions (Dirichlet)
- Privacy-preserving training without centralizing raw data

### Knowledge Distillation
- Teacher-student architecture with adaptive knowledge distillation
- Multiple loss components: KL divergence, feature matching, attention transfer
- Configurable temperature and loss weighting

### Edge Deployment
- **TensorFlow Lite** export with INT8 post-training quantization
- Model size: **1.76 MB** (3.4× compression)
- **14.5 ms latency** on mid-range Android devices
- XNNPACK CPU delegate support (all devices) + optional NNAPI

### Multi-Dataset Support
- **PlantVillage**: 47,394 images across 36 crop-disease classes
- **PlantDoc**: 2,670 field images for domain gap evaluation
- Automatic class mapping and metadata generation

### Comprehensive Evaluation
- Per-class metrics with confusion matrices
- Cross-domain generalization analysis
- Statistical significance testing with multiple random seeds
- Communication efficiency tracking

---

<a id="architecture"></a>
## 🏗️ Architecture

### System Design

```
┌─────────────────────────────────────────────────────────┐
│          Federated Learning Orchestration              │
├─────────────────────────────────────────────────────────┤
│  Server (Aggregation)  ←→  Multiple Clients (Training)  │
│  • FedAvg / FedProx         • Local SGD epochs          │
│  • Model aggregation        • Non-IID data sampling     │
│  • Communication tracking   • Local validation          │
└──────────────────────┬────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
   ┌────▼──┐    ┌──────▼──────┐  ┌───▼──────────┐
   │ ViT    │    │  MobileNet  │  │ Knowledge    │
   │Teacher │───→   Student    │──→Distillation │
   │(CIFAR) │    │  (Edge)     │  │ Loss         │
   └────────┘    └─────────────┘  └──────────────┘
        │              │                   │
        └──────────────┼───────────────────┘
                       │
        ┌──────────────▼──────────────┐
        │  Edge Optimization          │
        │  • TFLite quantization      │
        │  • Model compression        │
        │  • Benchmark on real device │
        └─────────────────────────────┘
```

### Module Organization

| Module | Purpose |
|--------|---------|
| `config/` | YAML-based configuration management |
| `data/` | Dataset loaders, splitting, augmentation, non-IID sampling |
| `models/` | Teacher (ViT) and student (MobileNet) architectures |
| `core/` | Federated learning server/client, aggregation strategies |
| `distillation/` | Knowledge distillation losses and training |
| `optimization/` | Quantization and edge optimization |
| `evaluation/` | Metrics, confusion matrices, statistical analysis |
| `deployment/` | TFLite export, benchmarking, device inference |
| `experiments/` | Multi-run orchestration and configuration management |

---

<a id="getting-started"></a>
## 🚀 Getting Started

### Prerequisites

- **Python 3.9+**
- **CUDA 11.8+** (optional, for GPU acceleration)
- **4+ GB RAM** (8+ GB recommended for multi-seed runs)
- **Linux/macOS** (Windows not tested)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RaiyanJiyon/fed-edge-crop.git
   cd fed-edge-crop
   ```

2. **Create virtual environment:**
   ```bash
   python3.9 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```bash
   python -c "import torch, timm, sklearn; print('✓ All core packages installed')"
   ```

### Dataset Setup

**PlantVillage Dataset:**
1. Download from [Kaggle: PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
2. Extract to `data/plantvillage_dataset/` (expects `color/` subdirectory)
3. Metadata automatically generated on first run

**PlantDoc Dataset (Optional):**
1. Download from [GitHub: PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)
2. Extract to `data/plantdoc_dataset/`

**Verify Setup:**
```bash
python -c "from data.dataset_loaders import PlantVillageLoader; \
           loader = PlantVillageLoader('data/plantvillage_dataset'); \
           print(f'Loaded {len(loader.images)} images, {len(loader.classes)} classes')"
```

---

<a id="usage"></a>
## 📊 Usage

### 1. Basic Federated Training

**Run default IID federated setup:**
```bash
python -m core.federated_training \
    --config config/config.yaml \
    --experiment fed_avg_iid \
    --seed 42
```

**Expected output:**
```
[Round 01] Loss: 2.341 | Val Acc: 31.2% | Val F1: 0.289
[Round 02] Loss: 1.895 | Val Acc: 45.7% | Val F1: 0.432
...
[Round 50] Loss: 0.142 | Val Acc: 87.3% | Val F1: 0.851
Training complete. Model saved to results/fed_avg_iid_seed42.pt
```

### 2. Non-IID Federated Learning with Knowledge Distillation

**Run non-IID + KD setup:**
```bash
python -m core.federated_training \
    --config config/config.yaml \
    --experiment fed_avg_nonIID_kd \
    --seed 42 \
    --kd_alpha 0.5 \
    --kd_temperature 4.0
```

### 3. Run Multi-Seed Experiments (Statistical Significance)

**Execute 5-seed random runs for reproducibility:**
```bash
python -m experiments.run_experiments \
    --config experiments/configs/multiseed_5runs.yaml \
    --output_dir results/multiseed_5seeds
```

Generates:
- Individual seed results in `results/multiseed_5seeds/seed_{i}/`
- Summary statistics in `results/multiseed_5seeds/summary_table.csv`
- Mean ± Std across all metrics

### 4. Edge Model Export & Benchmarking

**Export trained model to TensorFlow Lite:**
```bash
python -m deployment.export_tflite \
    --model_path results/fed_avg_nonIID_kd_seed42.pt \
    --output_dir deployment/models/ \
    --quantize int8
```

**Benchmark on real device (Android):**
```bash
# Push model to device via ADB
adb push deployment/models/model.tflite /data/local/tmp/

# Run benchmark (requires app or test harness)
python -m deployment.edge_benchmarking \
    --model_path deployment/models/model.tflite \
    --device_type samsung_a31 \
    --num_iterations 100
```

Expected performance on Samsung Galaxy A31:
- Model size: 1.76 MB
- Latency: 14.5 ± 1.2 ms per inference
- Throughput: 69 FPS
- Peak memory: ~11 MB

### 5. Evaluation & Analysis

**Generate confusion matrices and per-class metrics:**
```bash
python -m evaluation.cross_domain_eval \
    --source_model results/fed_avg_nonIID_kd_seed42.pt \
    --source_data plantvillage \
    --target_data plantdoc \
    --output_dir results/evaluation/
```

**Statistical analysis:**
```bash
python -m evaluation.statistical_analysis \
    --results_file results/multiseed_5seeds/summary_table.csv \
    --output_dir results/stats/ \
    --alpha 0.05
```

---

<a id="results"></a>
## 📈 Results

### Primary Model Performance (5-Seed Statistical Results)

| Configuration | Data Partition | KD Enabled | Source Acc (%) | Source F1 (%) | Target Acc (%) | Target F1 (%) | Domain Gap (Acc pp) |
|---|---|---|---|---|---|---|---|
| **Centralized (Baseline)** | Single-Node | No | 99.78% | 99.64% | 17.46% | 12.90% | 82.32 pp |
| **FedAvg** | IID | No | 99.24 ± 0.39% | 98.42 ± 0.52% | 17.75 ± 4.31% | 12.47 ± 3.21% | 81.49 pp |
| **FedAvg** | Non-IID ($\alpha=0.1$) | No | 93.07 ± 1.95% | 83.25 ± 0.39% | **17.46 ± 2.17%** | **11.21 ± 1.51%** | 75.61 pp |
| **FedProx** | Non-IID ($\alpha=0.1$) | No | 91.18 ± 0.41% | 82.60 ± 0.57% | 18.02 ± 0.54% | 10.29 ± 0.70% | 73.16 pp |
| **FedAvg + KD** | IID | Yes | 98.60 ± 0.45% | 97.38 ± 0.43% | 16.43 ± 2.84% | 11.60 ± 2.05% | 82.17 pp |
| **FedAvg + KD** | Non-IID ($\alpha=0.1$) | Yes | 85.41 ± 0.37% | 74.01 ± 0.27% | 13.32 ± 1.09% | 9.73 ± 1.29% | 72.09 pp |
| **FedProx + KD** | Non-IID ($\alpha=0.1$) | Yes | 84.01 ± 0.27% | 72.47 ± 0.37% | 13.35 ± 0.51% | 8.99 ± 0.98% | 70.66 pp |

### Edge Deployment Performance (Samsung Galaxy A31)

| Metric | Value | Device | Notes |
|---|---|---|---|
| Model Size (INT8 TFLite) | **1.76 MB** | All | 3.4× compression vs FP32 (5.96 MB) |
| Latency (4-thread CPU) | **14.47 ms** | Galaxy A31 | 4-thread XNNPACK CPU delegate |
| Throughput | **68.9 FPS** | Galaxy A31 | Real-time camera inference speed |
| Runtime Memory | **~10.86 MB** | Galaxy A31 | Peak RAM usage during inference |
| Accuracy Loss (Quantized) | **< 0.2%** | Galaxy A31 | Negligible change on target domain |

### Key Insights

✅ **Privacy-Preserving:** Raw plant images never leave client devices  
✅ **Scalable:** Supports 10+ simulated clients with non-IID data  
✅ **Edge-Ready:** Real-time inference on mid-range Android devices  
⚠️ **Domain Gap:** Significant gap between lab (PlantVillage) and field (PlantDoc) data  
⚠️ **Knowledge Distillation:** Mixed results—requires careful hyperparameter tuning  

---

<a id="project-structure"></a>
## 📁 Project Structure

```
fed-edge-crop/
├── README.md                              # Main overview & quick links
├── LICENSE                                # MIT License
├── config/
│   ├── config.yaml                        # Master configuration
│   └── config_loader.py                   # Config validation & loading
│
├── docs/                                  # Project Documentation Suite
│   ├── PLANNING.md                        # Step 1: Project planning
│   ├── FEATURE.md                         # Step 2: Feature specifications
│   ├── DESIGN.md                          # Step 3: Architecture design
│   ├── DEPLOYMENT.md                      # Edge device deployment guide
│   ├── API_DOCUMENTATION.md               # Complete API reference
│   ├── EXPERIMENTAL_RESULTS.md            # Empirical performance reports
│   ├── CONTRIBUTING.md                    # Developer & PR guidelines
│   └── TROUBLESHOOTING.md                 # System troubleshooting
│
├── data/
│   ├── dataset_loaders.py                 # PlantVillage, PlantDoc loaders
│   ├── data_splitter.py                   # Train/val/test splitting
│   ├── augmentation.py                    # Image augmentation pipelines
│   ├── data_utils.py                      # Normalization, resizing
│   ├── class_mapping.py                   # Class name → ID mapping
│   ├── non_iid_sampler.py                 # Dirichlet non-IID distribution
│   ├── plantvillage_metadata.json         # Class metadata (auto-generated)
│   └── plantdoc_metadata.json             # Field data metadata
│
├── models/
│   ├── teacher_vit.py                     # Vision Transformer teacher
│   ├── student_mobilenet.py               # MobileNet student (edge)
│   ├── model_factory.py                   # Model instantiation
│   └── model_utils.py                     # Common utilities
│
├── core/
│   ├── federated_training.py              # Main FL orchestration
│   ├── federated_server.py                # Server aggregation (FedAvg, FedProx)
│   ├── federated_client.py                # Client local training
│   ├── aggregation_strategies.py          # Aggregation algorithms
│   └── communication_tracker.py           # Track communication costs
│
├── distillation/
│   ├── distillation_loss.py               # KL divergence + feature matching
│   ├── adaptive_kd_loss.py                # Adaptive temperature scheduling
│   └── teacher_student_integration.py     # Training loop integration
│
├── optimization/
│   ├── quantizer.py                       # INT8 post-training quantization
│   └── optimization_utils.py              # General optimization utilities
│
├── evaluation/
│   ├── metrics.py                         # Standard metrics (F1, precision, recall)
│   ├── confusion_matrix.py                # Per-class confusion matrices
│   ├── cross_domain_eval.py               # Source → target evaluation
│   ├── statistical_analysis.py            # Significance testing, confidence intervals
│   └── analysis_utils.py                  # Plotting and summary statistics
│
├── deployment/
│   ├── export_tflite.py                   # PyTorch → TensorFlow Lite
│   ├── inference.py                       # TFLite inference wrapper
│   ├── edge_benchmarking.py               # Performance benchmarks
│   ├── benchmarking_utils.py              # ADB integration, device profiling
│   ├── preprocessing.py                   # Input normalization for TFLite
│   └── models/                            # Exported .tflite files
│
├── experiments/
│   ├── experiment_manager.py              # Multi-run orchestration
│   ├── experiment_config.py               # Experiment configuration class
│   ├── run_experiments.py                 # CLI for batch runs
│   └── configs/
│       ├── fed_avg_iid.yaml               # IID federated baseline
│       ├── fed_avg_nonIID_kd.yaml        # Non-IID + knowledge distillation
│       └── multiseed_5runs.yaml           # 5-seed statistical experiments
│
├── tests/
│   ├── conftest.py                        # Pytest fixtures
│   └── test_*.py                          # Unit tests
│
├── notebooks/
│   ├── EDA_plantvillage.ipynb            # Exploratory data analysis
│   ├── EDA_plantdoc.ipynb                # Field data exploration
│   ├── Phase2_KD_Ablation_Analysis.ipynb # Knowledge distillation ablations
│   └── results_analysis.ipynb            # Results visualization
│
├── results/
│   ├── multiseed_results.csv              # Multi-seed summary
│   ├── confusion_matrices/                # Per-method confusion matrices
│   └── figures/                           # Generated plots & tables
│
├── paper/
│   ├── main.tex                           # LaTeX manuscript
│   ├── bibliography.bib                   # References
│   └── figures/                           # Publication figures
│
├── scripts/
│   ├── create_sample_subset.py            # Create sample subset for testing
│   ├── regen_figures.py                   # Regenerate result visualizations
│   └── verify_figure_data.py              # Validate figure data
│
├── requirements.txt                       # Training dependencies
└── requirements-export.txt                # TFLite export dependencies
```

---

<a id="configuration"></a>
## 🔬 Configuration

### Master Configuration (config/config.yaml)

```yaml
# Data settings
dataset:
  source: plantvillage
  target: plantdoc
  image_size: 224
  batch_size: 32
  num_workers: 4

# Model settings
model:
  teacher:
    name: vit_base_patch16_224
    pretrained: true
  student:
    name: mobilenet_v3_small
    input_channels: 3

# Federated learning settings
fl:
  num_clients: 10
  num_rounds: 50
  local_epochs: 5
  sampling_rate: 1.0
  strategy: fedavg  # or fedprox
  non_iid_alpha: 0.1  # Dirichlet parameter

# Knowledge distillation settings
kd:
  enabled: true
  alpha: 0.5  # Weight for KD loss
  temperature: 4.0
  feature_matching: true

# Optimization settings
optimization:
  optimizer: sgd
  learning_rate: 0.01
  momentum: 0.9
  weight_decay: 1e-4
```

### Running with Custom Configs

```bash
# Override specific parameters
python -m core.federated_training \
    --config config/config.yaml \
    --dataset.batch_size 64 \
    --fl.num_clients 20 \
    --kd.temperature 8.0 \
    --seed 123
```

---

<a id="testing"></a>
## 🧪 Testing

### Run Unit Tests

```bash
# All tests
pytest tests/ -v

# Specific test file
pytest tests/test_federated_server.py -v

# With coverage
pytest tests/ --cov=core --cov=models --cov-report=html
```

### Reproduce Paper Results

```bash
# Run all multi-seed experiments from paper
bash scripts/reproduce_paper_results.sh

# View final summary
cat results/multiseed_5seeds/summary_table.csv
```

---

<a id="edge-device-deployment"></a>
## 📱 Edge Device Deployment

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) or [`README_DEPLOYMENT.md`](README_DEPLOYMENT.md) for comprehensive edge deployment guide:
- Android device setup (Samsung Galaxy A31, etc.)
- ADB model transfer
- On-device benchmarking
- App integration examples

---

<a id="citation"></a>
## 📚 Citation

If you use this codebase in your research, please cite:

```bibtex
@article{fed-edge-crop2026,
  title={Fed-EdgeCrop: Federated Learning with Knowledge Distillation for 
         Plant Disease Detection on Edge Devices},
  author={Md. Raiyan Ur Rahman Jiyon},
  journal={IEEE IoT Journal},
  year={2026},
  volume={X},
  pages={XX--XX}
}
```

---

<a id="license"></a>
## 📄 License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) file for details.

---

<a id="contributing"></a>
## 🤝 Contributing

Contributions are welcome! Please review [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md):

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install dev dependencies
pip install -r requirements.txt pytest black isort flake8

# Format code
black core/ models/ data/ --line-length 100
isort core/ models/ data/ --profile black

# Lint
flake8 core/ models/ data/ --max-line-length 100
```

---

<a id="related-resources"></a>
## 🔗 Related Resources

- **PlantVillage Dataset:** https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- **PlantDoc Dataset:** https://github.com/pratikkayal/PlantDoc-Dataset
- **TensorFlow Lite:** https://www.tensorflow.org/lite
- **Federated Learning:** https://www.tensorflow.org/federated
- **Knowledge Distillation:** https://arxiv.org/abs/1503.02531

---

<a id="known-limitations"></a>
## ⚠️ Known Limitations

1. **Domain Gap:** Significant gap between lab images (PlantVillage) and field images (PlantDoc)
   - Source accuracy: 99%+
   - Target accuracy: 12-14%
   - Recommend ensemble methods or domain adaptation techniques

2. **Knowledge Distillation:** Mixed results—carefully tune α and temperature
   - Can reduce accuracy if hyperparameters not optimized
   - Consider ablation studies before deploying

3. **Non-IID Performance:** Non-IID training slower convergence than IID
   - Expect 20-30% more rounds for convergence
   - Increase local epochs to compensate

4. **Computational Requirements:** Multi-seed experiments require significant GPU time
   - 5-seed run: ~24-48 hours on single GPU
   - Parallelize across multiple GPUs if available

---

<a id="troubleshooting"></a>
## 🐛 Troubleshooting

See [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) for full guide.

**Q: CUDA out of memory errors**
```bash
# Reduce batch size in config.yaml
dataset.batch_size: 16  # default is 32

# Or run on CPU
python -m core.federated_training --device cpu
```

**Q: Dataset loading fails**
```bash
# Verify dataset structure
python -c "from data.dataset_loaders import verify_dataset_structure; \
           verify_dataset_structure('data/plantvillage_dataset/')"
```

**Q: TensorFlow Lite export fails**
```bash
# Install export dependencies
pip install -r requirements-export.txt
```

---

<a id="contact-and-support"></a>
## 👤 Contact & Support

For questions or issues:
- Open an [issue](https://github.com/RaiyanJiyon/fed-edge-crop/issues) on GitHub
- Email: [EMAIL_ADDRESS]
- Check [`docs/DESIGN.md`](docs/DESIGN.md), [`docs/FEATURE.md`](docs/FEATURE.md), and [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md) for architecture details

---

<a id="academic-context"></a>
## 🎓 Academic Context

This project was developed as part of research on privacy-preserving machine learning for edge devices in agricultural applications. The work combines:

- **Federated Learning** for decentralized training without sharing raw data
- **Knowledge Distillation** for efficient model compression
- **Edge Optimization** for real-time inference on resource-constrained devices

Key innovations:
- Non-IID data handling with Dirichlet distribution sampling
- Multi-loss knowledge distillation framework
- Real-world validation on actual Android devices

---

**Last Updated:** August 2026  
**Maintainer:** Raiyan Jiyon  
**Status:** Active Development
