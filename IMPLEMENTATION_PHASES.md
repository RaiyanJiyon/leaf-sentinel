# Fed-EdgeCrop: Phase-by-Phase Implementation Guide

> **Document Version:** 1.0 (May 4, 2026)
> **Status:** IMPLEMENTATION PLAN (SDLC Step 4)
> **Feeds from:** DESIGN.md (Step 3)
> **Purpose:** Complete code-level checklist to implement the project phase by phase. Work one phase at a time. Each phase is self-contained and produces a runnable deliverable.

---

## How to Use This Document

1. **Pick a phase.** Start with Phase 0, then proceed in order.
2. **Create every file listed** under that phase (use the file list and implementation notes).
3. **Run the phase validation test** at the end of each phase to confirm it works before moving on.
4. **Mark checkboxes** as you go to track progress.
5. **Never skip a phase.** Each phase builds on the previous one.

---

## Dependency Order (Critical Path)

```
Phase 0: Scaffolding + Config
    ↓
Phase 1: Data Pipeline
    ↓
Phase 2: Model Architecture
    ↓
Phase 3: Knowledge Distillation
    ↓
Phase 4: Federated Learning Engine
    ↓
Phase 5: Training Baselines
    ↓
Phase 6: Evaluation & Metrics
    ↓
Phase 7: Edge Optimization & Export
    ↓
Phase 8: Experiment Orchestration
    ↓
Phase 9: Deployment & Benchmarking
    ↓
Phase 10: Optional Ablations & Polish
```

---

## Phase 0: Project Scaffolding & Configuration

**Goal:** Empty-but-structured repository with working config system. No ML yet.
**Environment:** Local CPU (laptop). No GPU needed.
**Estimated effort:** 1–2 days.

### Files to Create

#### 0.1 Directory Skeleton
Create these empty `__init__.py` files and directories:

- [ ] `config/__init__.py`
- [ ] `data/__init__.py`
- [ ] `models/__init__.py`
- [ ] `core/__init__.py`
- [ ] `distillation/__init__.py`
- [ ] `optimization/__init__.py`
- [ ] `evaluation/__init__.py`
- [ ] `deployment/__init__.py`
- [ ] `experiments/__init__.py`
- [ ] `experiments/configs/` (empty dir)
- [ ] `utils/__init__.py`
- [ ] `scripts/` (empty dir)
- [ ] `tests/` (empty dir)
- [ ] `notebooks/` (empty dir)
- [ ] `results/` (empty dir — gitignored except `.gitkeep`)

#### 0.2 `config/config.yaml`
Master configuration file. All hyperparameters live here. No hardcoding anywhere else.

```yaml
# ── Environment ──────────────────────────────────────────────────────────────
environment:
  is_cloud: false          # Set true on Kaggle/Colab
  device: "cpu"            # "cuda" on cloud
  num_workers: 4
  seed: 42

# ── Data paths ───────────────────────────────────────────────────────────────
data:
  # Local dev (sample subset)
  local_sample_plantvillage: "./data/sample_subset/plantvillage"
  local_sample_plantdoc:     "./data/sample_subset/plantdoc"
  # Full datasets (cloud)
  kaggle_plantvillage_path: "/kaggle/input/plantvillage-dataset/color"
  kaggle_plantdoc_train:    "/kaggle/input/plantdoc-dataset/train"
  kaggle_plantdoc_test:     "/kaggle/input/plantdoc-dataset/test"
  # Full datasets (Colab / local full)
  colab_plantvillage_path:  "/content/drive/MyDrive/datasets/plantvillage/color"
  colab_plantdoc_path:      "/content/drive/MyDrive/datasets/plantdoc"
  # Splits
  plantvillage_train_ratio: 0.6
  plantvillage_val_ratio:   0.2
  plantvillage_test_ratio:  0.2
  plantdoc_val_ratio:       0.2   # 20% of PlantDoc train → val
  num_classes: 37
  seed: 42
  # Augmentation
  input_size: [224, 224]
  imagenet_mean: [0.485, 0.456, 0.406]
  imagenet_std:  [0.229, 0.224, 0.225]
  aug_train:
    flip_p:         0.5
    jitter_brightness: 0.2
    jitter_contrast:   0.2
    jitter_saturation: 0.2
    blur_sigma_min: 0.5
    blur_sigma_max: 1.5
    rotate_degrees: 15
  aug_test:
    center_crop: false   # Resize-only for v1

# ── Models ───────────────────────────────────────────────────────────────────
models:
  teacher:
    name: "vit_base"          # vit_base | efficientnet_b3
    timm_name: "vit_base_patch16_224"
    num_classes: 37
    pretrained: true
    freeze_backbone: false
  student:
    name: "mobilenetv3_small" # mobilenetv3_small | mobilenetv3_large
    num_classes: 37
    pretrained: true
    freeze_backbone: false

# ── Federated Learning ────────────────────────────────────────────────────────
federated_learning:
  algorithm: "fedprox"  # fedavg | fedprox
  num_clients: 10
  num_rounds: 100
  local_epochs: 5
  batch_size: 32
  learning_rate: 0.01
  momentum: 0.9
  fedprox_mu: 0.01          # Proximal coefficient (FedProx only)
  iid_mode: false           # true = IID split, false = non-IID
  non_iid_alpha: 0.1        # Dirichlet α (only used if iid_mode=false)
  val_every_n_rounds: 5     # Evaluate on target domain every N rounds

# ── Knowledge Distillation ───────────────────────────────────────────────────
knowledge_distillation:
  enabled: true
  temperature: 4.0          # T ∈ [2, 20]
  alpha: 0.5                # Weight for CE loss (1-alpha for KD loss)
  adaptive: false           # Entropy-based adaptive weighting (optional)

# ── Edge Deployment ───────────────────────────────────────────────────────────
edge_deployment:
  quantize: true
  quantization_type: "int8" # int8 | fp32
  calibration_size: 500     # Images for PTQ calibration
  export_formats: ["tflite"]
  benchmark_runs: 100
  benchmark_threads: 4
  target_latency_ms: 250

# ── Results ───────────────────────────────────────────────────────────────────
results:
  root: "./results"
  save_best_model: true
  save_latest_every_n_rounds: 10
```

#### 0.3 `config/config_loader.py`
Load, validate, and expose config as a typed object.

**Key functions / classes:**
```
load_config(config_path: str | Path) -> dict
    - Read YAML
    - Validate required top-level keys: environment, data, models,
      federated_learning, knowledge_distillation, edge_deployment
    - Raise ValueError with informative message on missing key
    - Return raw dict (simple dict access throughout codebase)

get_data_root(config: dict, dataset: str, env: str = None) -> Path
    - dataset: "plantvillage" | "plantdoc_train" | "plantdoc_test"
    - env: auto-detect from config['environment']['is_cloud']
    - Returns correct path for local sample, Kaggle, or Colab
    - Raises DataLoadError if path does not exist

save_config(config: dict, output_path: Path) -> None
    - Write config dict to YAML at output_path
```

#### 0.4 `utils/exceptions.py`
Custom exception hierarchy. Import from here everywhere.

```python
class FedEdgeCropError(Exception): ...
class DataLoadError(FedEdgeCropError): ...
class ModelError(FedEdgeCropError): ...
class FederatedLearningError(FedEdgeCropError): ...
class QuantizationError(FedEdgeCropError): ...
class EvaluationError(FedEdgeCropError): ...
class ConfigError(FedEdgeCropError): ...
```

#### 0.5 `utils/logging_utils.py`
Standard logging setup used by all modules.

```python
def get_logger(name: str, log_file: Path = None) -> logging.Logger
    - Returns configured logger
    - Writes to console + optional log file
    - Format: "%(asctime)s | %(name)s | %(levelname)s | %(message)s"

def setup_root_logger(log_dir: Path, level: str = "INFO") -> None
    - Call once at startup in main scripts
```

#### 0.6 `utils/reproducibility.py`
Seed setting and environment metadata capture.

```python
def set_seeds(seed: int = 42) -> None
    - Sets: random, numpy, torch, torch.cuda seeds
    - Sets torch.backends.cudnn.deterministic = True
    - Sets torch.backends.cudnn.benchmark = False

def get_environment_metadata(seed: int, config: dict) -> dict
    - Returns dict: python_version, torch_version, cuda_version,
      gpu_model, cpu_count, hostname, timestamp, seed, git_commit
    - git_commit: run subprocess("git rev-parse HEAD") safely

def save_metadata(metadata: dict, output_path: Path) -> None
    - Write as JSON
```

#### 0.7 `utils/results_manager.py`
Results directory management and metric logging.

```python
def create_results_dir(root: str, experiment_name: str) -> Path
    - Creates: results/{experiment_name}_{YYYY-MM-DD_HH-MM-SS}/
    - Creates subdirs: visualizations/, checkpoints/
    - Returns Path to experiment dir

def append_csv_row(csv_path: Path, row: dict) -> None
    - Append a row (dict) to CSV; writes header if file is new

def save_json(data: dict, path: Path) -> None
    - JSON dump with indent=2

def load_json(path: Path) -> dict
    - JSON load; raise FileNotFoundError with message
```

#### 0.8 `utils/helpers.py`
General utility functions.

```python
def count_parameters(model: torch.nn.Module) -> int
    - Sum of all trainable parameters

def model_size_mb(model: torch.nn.Module) -> float
    - FP32 size in MB: count_parameters * 4 / 1e6

def format_duration(seconds: float) -> str
    - "2h 34m 15s" format

def get_git_commit() -> str
    - Returns current HEAD hash or "unknown"
```

#### 0.9 `requirements.txt`
```
torch>=2.0.0
torchvision>=0.15.0
tensorflow>=2.12.0
numpy>=1.24.0
Pillow>=9.5.0
PyYAML>=6.0
pandas>=1.5.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.2.0
tqdm>=4.65.0
timm>=0.9.0
onnx>=1.14.0
onnx2tf>=1.17.0
```

#### 0.10 `requirements_edge.txt`
```
tensorflow>=2.12.0
numpy>=1.24.0
Pillow>=9.5.0
```

#### 0.11 `.gitignore`
```
# Full datasets (never commit)
data/plantvillage dataset/
data/platdoc dataset/
data/sample_subset/plantvillage/
data/sample_subset/plantdoc/
# Commit the sample_subset structure but not the full images
# (add images manually or via create_sample_subset.py)

# Model artifacts
results/
models/checkpoints/
*.pt
*.pth
*.tflite
*.onnx

# Python
__pycache__/
*.pyc
*.egg-info/
.venv/
venv/
dist/
build/

# Notebooks checkpoints
.ipynb_checkpoints/

# Logs
*.log

# Keep empty dirs
!results/.gitkeep
!data/sample_subset/.gitkeep
```

### Phase 0 Validation Test
Run this to confirm Phase 0 is complete:
```bash
python -c "
from config.config_loader import load_config
cfg = load_config('config/config.yaml')
print('Config loaded OK:', list(cfg.keys()))

from utils.exceptions import DataLoadError
from utils.logging_utils import get_logger
from utils.reproducibility import set_seeds, get_environment_metadata
from utils.results_manager import create_results_dir
from utils.helpers import format_duration

set_seeds(42)
logger = get_logger('phase0')
logger.info('Phase 0 validation passed.')
"
```
Expected: prints config keys, logs "Phase 0 validation passed." with no errors.

---

## Phase 1: Data Pipeline

**Goal:** Load PlantVillage + PlantDoc, split data, apply augmentation, create sample subset for local dev.
**Environment:** Local CPU (sample subset). Full dataset on cloud.
**Estimated effort:** 4–6 days.

### Files to Create

#### 1.1 `scripts/create_sample_subset.py`
**Run first.** Creates `data/sample_subset/` from full datasets (or from existing full paths).

**CLI usage:** `python scripts/create_sample_subset.py --pv_root <path> --pd_root <path> --per_class 10 --seed 42`

**What it does:**
- For each of the 37 PlantVillage classes: randomly sample 10 images → copy to `data/sample_subset/plantvillage/<class>/`
- For each of the 28 PlantDoc classes: randomly sample 5 images → copy to `data/sample_subset/plantdoc/train/<class>/` and `data/sample_subset/plantdoc/test/<class>/`
- Prints: total images copied, disk size
- Saves: `data/sample_subset/metadata.json` (seed, per_class count, timestamp)

#### 1.2 `data/class_mapping.py`
Canonical class definitions — single source of truth for label IDs.

```python
# 37 PlantVillage classes after filtering (alphabetically sorted → label IDs 0-36)
PLANTVILLAGE_CLASSES: list[str] = [...]   # 37 class folder names

# 28 PlantDoc classes (as they appear in dataset)
PLANTDOC_CLASSES: list[str] = [...]       # 28 class folder names

# Maps PlantDoc class name → PlantVillage label ID
# (manual mapping, based on overlap analysis in PLANNING.md)
PLANTDOC_TO_PLANTVILLAGE: dict[str, int] = {...}

# Reverse: PlantVillage label ID → canonical crop name
LABEL_TO_CROP: dict[int, str] = {...}

def get_class_id(class_name: str) -> int: ...
def get_class_name(class_id: int) -> str: ...
```

**Implementation note:** Hard-code the 37 class names and the PlantDoc→PlantVillage mapping. This never changes. Do not auto-discover at runtime.

**Excluded classes** (document here):
- `Orange___Haunglongbing_(Citrus_greening)` — no PlantDoc equivalent
- `Tomato___Target_Spot` — no PlantDoc equivalent

#### 1.3 `data/dataset_loaders.py`
PyTorch Dataset classes for PlantVillage and PlantDoc.

**Classes and key methods:**

```
DatasetMetadata (dataclass)
    name: str
    root_path: Path
    num_classes: int
    num_images: int
    class_names: list[str]
    class_to_count: dict[str, int]
    seed: int

PlantVillageDataset(torch.utils.data.Dataset)
    __init__(root_path, split_indices, transform, seed=42)
        - split_indices: list[int] — indices into the full image list for this split
    __len__() -> int
    __getitem__(idx) -> (Tensor[3,224,224], int, str)
        - Returns: (image tensor, label_id, class_name)
    @staticmethod
    scan_directory(root_path: Path) -> list[tuple[Path, int, str]]
        - Walk root_path/<class>/*.jpg
        - Filter to PLANTVILLAGE_CLASSES only (skip excluded)
        - Return list of (image_path, label_id, class_name)
        - Sort deterministically
    @staticmethod
    validate(root_path: Path) -> DatasetMetadata
        - Check all 37 class folders exist
        - Count images per class
        - Log warning if counts deviate >10% from expected
        - Save/return metadata

PlantDocDataset(torch.utils.data.Dataset)
    __init__(root_path, split='train', transform, seed=42)
        - split: 'train' | 'val' | 'test'
    __len__() -> int
    __getitem__(idx) -> (Tensor[3,224,224], int, str)
        - label_id mapped via PLANTDOC_TO_PLANTVILLAGE
    @staticmethod
    scan_directory(root_path: Path, split: str) -> list[tuple[Path, int, str]]
    @staticmethod
    validate(root_path: Path) -> DatasetMetadata

def get_dataset_loader(
    dataset_name: str,       # 'plantvillage' | 'plantdoc'
    root_path: Path,
    split: str,
    transform=None,
    seed: int = 42
) -> torch.utils.data.Dataset
```

**Image loading:** Use `PIL.Image.open(path).convert('RGB')`. Catch and skip corrupted images with a warning log.

#### 1.4 `data/data_splitter.py`
Stratified and Dirichlet non-IID splits.

```
DataSplit (dataclass)
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]
    split_ratios: dict[str, float]
    seed: int

ClientDistribution (dataclass)
    client_id: int
    image_indices: list[int]
    class_distribution: dict[int, int]   # {label_id: count}
    num_images: int

class StratifiedSplitter
    @staticmethod
    split(
        image_paths: list[Path],
        labels: list[int],
        train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
        seed=42
    ) -> DataSplit
        - Use sklearn.model_selection.StratifiedShuffleSplit
        - No label leakage, class distribution preserved
        - Save split to data/splits/plantvillage_split.json for reproducibility

class NonIIDSplitter
    @staticmethod
    split_dirichlet(
        image_paths: list[Path],
        labels: list[int],
        num_clients=10,
        alpha=0.1,
        seed=42
    ) -> list[ClientDistribution]
        - For each class c, sample proportions from Dirichlet(alpha)
        - Assign images to clients based on proportions
        - Ensure every client gets ≥1 image per class (clip small classes)
        - Save per-client distributions to data/splits/non_iid_alpha{alpha}_seed{seed}.json

    @staticmethod
    split_iid(
        image_paths: list[Path],
        labels: list[int],
        num_clients=10,
        seed=42
    ) -> list[ClientDistribution]
        - Shuffle, divide evenly
        - Save to data/splits/iid_seed{seed}.json

def log_client_distributions(distributions: list[ClientDistribution], output_path: Path) -> None
    - Save JSON with per-client class counts and statistics
    - Print summary: min/max/mean images per client, classes per client
```

#### 1.5 `data/augmentation.py`
torchvision transform pipelines.

```
class AugmentationPipeline:

    @staticmethod
    get_train_transforms(config: dict) -> transforms.Compose
        - Resize((224, 224))
        - RandomHorizontalFlip(p=config['aug_train']['flip_p'])
        - ColorJitter(brightness, contrast, saturation from config)
        - GaussianBlur(kernel_size=3, sigma=(...))
        - RandomRotation(degrees=config['aug_train']['rotate_degrees'])
        - ToTensor()
        - Normalize(mean=config['imagenet_mean'], std=config['imagenet_std'])

    @staticmethod
    get_test_transforms(config: dict) -> transforms.Compose
        - Resize((224, 224))
        - ToTensor()
        - Normalize(mean=config['imagenet_mean'], std=config['imagenet_std'])

    @staticmethod
    from_config(config: dict, split: str) -> transforms.Compose
        - split: 'train' | 'val' | 'test'
        - Returns train or test transforms accordingly
```

#### 1.6 `data/data_utils.py`
Small helpers used across the data module.

```python
def compute_image_hash(path: Path) -> str: ...     # MD5 for duplicate detection
def check_no_overlap(set_a: list[int], set_b: list[int]) -> bool: ...
def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor: ...
    # For weighted sampling / weighted loss
def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int = 42
) -> DataLoader: ...
    # Wrapper with reproducible worker seeds
```

#### 1.7 `data/plantvillage_metadata.json` (generated)
Generated by running `PlantVillageDataset.validate(root)`. Commit this file after first generation.

```json
{
  "name": "plantvillage",
  "num_classes": 37,
  "total_images": 47394,
  "class_counts": { "Apple___Apple_scab": 630, ... },
  "excluded_classes": ["Orange___Haunglongbing_(Citrus_greening)", "Tomato___Target_Spot"],
  "seed": 42,
  "generated_at": "2026-05-..."
}
```

#### 1.8 `data/plantdoc_metadata.json` (generated)
Same structure, generated by `PlantDocDataset.validate(root)`.

### Phase 1 Validation Test
```bash
python -c "
import sys; sys.path.insert(0, '.')
from config.config_loader import load_config, get_data_root
from data.dataset_loaders import PlantVillageDataset, PlantDocDataset
from data.data_splitter import StratifiedSplitter, NonIIDSplitter
from data.augmentation import AugmentationPipeline
from pathlib import Path

cfg = load_config('config/config.yaml')

# Use sample subset
pv_root = Path(cfg['data']['local_sample_plantvillage'])
pd_root = Path(cfg['data']['local_sample_plantdoc'])

# Test augmentation
train_tf = AugmentationPipeline.get_train_transforms(cfg['data'])
test_tf = AugmentationPipeline.get_test_transforms(cfg['data'])
print('Augmentation OK')

# Test loaders (sample subset)
items = PlantVillageDataset.scan_directory(pv_root)
print(f'PlantVillage scan: {len(items)} items')

# Test splitter
labels = [item[1] for item in items]
paths  = [item[0] for item in items]
split = StratifiedSplitter.split(paths, labels, seed=42)
print(f'Split: train={len(split.train_indices)}, val={len(split.val_indices)}, test={len(split.test_indices)}')

# Test non-IID
dists = NonIIDSplitter.split_dirichlet(paths, labels, num_clients=10, alpha=0.1, seed=42)
print(f'Non-IID clients: {len(dists)}, images[0]={dists[0].num_images}')

print('Phase 1 validation PASSED')
"
```

---

## Phase 2: Model Architecture

**Goal:** Teacher (ViT-Base) and student (MobileNetV3-Small) models load cleanly, forward pass works, checkpointing works.
**Environment:** Local CPU (architecture validation). Full training on cloud.
**Estimated effort:** 2–3 days.

### Files to Create

#### 2.1 `models/teacher_vit.py`
ViT-Base teacher model.

```
load_teacher_vit(
    num_classes: int = 37,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    device: str = 'cpu'
) -> torch.nn.Module
    - Load timm.create_model('vit_base_patch16_224', pretrained=pretrained)
    - Replace head: model.head = nn.Linear(768, num_classes)
    - If freeze_backbone: freeze all params except head
    - Log: num parameters, FP32 model size (MB)
    - Return model moved to device
```

**Logging on load:**
```
[Teacher] ViT-Base loaded | params=86.4M | size=329.6 MB | pretrained=True
```

#### 2.2 `models/student_mobilenet.py`
MobileNetV3-Small student model.

```
load_student_mobilenet(
    num_classes: int = 37,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    device: str = 'cpu'
) -> torch.nn.Module
    - Load torchvision.models.mobilenet_v3_small(pretrained=pretrained)
    - Replace classifier[-1]: nn.Linear(1024, num_classes)
    - If freeze_backbone: freeze all except classifier
    - Log: num parameters, FP32 model size (MB)
    - Return model moved to device
```

**Logging on load:**
```
[Student] MobileNetV3-Small loaded | params=2.5M | size=9.6 MB | pretrained=True
```

#### 2.3 `models/model_factory.py`
Factory pattern for model creation from config.

```
SUPPORTED_TEACHERS = {'vit_base': load_teacher_vit}
SUPPORTED_STUDENTS = {'mobilenetv3_small': load_student_mobilenet}

def get_teacher(config: dict, device: str = 'cpu') -> torch.nn.Module
    - Read config['models']['teacher']
    - Call appropriate loader
    - Raise ModelError if name not in SUPPORTED_TEACHERS

def get_student(config: dict, device: str = 'cpu') -> torch.nn.Module
    - Read config['models']['student']
    - Call appropriate loader
    - Raise ModelError if name not in SUPPORTED_STUDENTS

def get_teacher_and_student(config: dict, device: str = 'cpu') -> tuple[Module, Module]
    - Convenience wrapper: returns (teacher, student)
```

#### 2.4 `models/model_utils.py`
Checkpointing and serialization utilities.

```
class ModelCheckpoint:

    @staticmethod
    save(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        loss: float,
        accuracy: float,
        filepath: Path,
        metadata: dict = None
    ) -> None
        - torch.save({state_dict, optimizer_state, epoch, loss, accuracy, metadata})
        - Log: "Saved checkpoint to {filepath}"

    @staticmethod
    load(
        filepath: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer = None,
        device: str = 'cpu'
    ) -> dict
        - map_location=device
        - Load state_dict into model
        - Load optimizer state if provided
        - Return {epoch, loss, accuracy, metadata}

    @staticmethod
    load_for_inference(
        filepath: Path,
        model: torch.nn.Module,
        device: str = 'cpu'
    ) -> None
        - Load model weights only (no optimizer, for evaluation/deployment)

def get_model_size_mb(filepath: Path) -> float
    - Return file size in MB (os.path.getsize / 1e6)
```

#### 2.5 `models/model_registry.py`
Static registry of available models and their metadata.

```python
MODEL_REGISTRY = {
    'vit_base': {
        'type': 'teacher',
        'params_m': 86.4,
        'size_mb_fp32': 329.6,
        'input_size': (224, 224),
        'timm_name': 'vit_base_patch16_224',
    },
    'mobilenetv3_small': {
        'type': 'student',
        'params_m': 2.5,
        'size_mb_fp32': 9.6,
        'size_mb_int8': 2.4,
        'input_size': (224, 224),
        'torchvision_name': 'mobilenet_v3_small',
    },
}

def get_model_info(name: str) -> dict: ...
def list_supported_models() -> list[str]: ...
```

### Phase 2 Validation Test
```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch
from config.config_loader import load_config
from models.model_factory import get_teacher_and_student
from models.model_utils import ModelCheckpoint
from utils.helpers import count_parameters, model_size_mb
from pathlib import Path

cfg = load_config('config/config.yaml')
teacher, student = get_teacher_and_student(cfg, device='cpu')

# Forward pass
x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    t_out = teacher(x)
    s_out = student(x)

print(f'Teacher output: {t_out.shape}')   # expect (2, 37)
print(f'Student output: {s_out.shape}')   # expect (2, 37)
assert t_out.shape == (2, 37)
assert s_out.shape == (2, 37)

# Checkpoint roundtrip
import tempfile, os
with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
    path = Path(f.name)
opt = torch.optim.SGD(student.parameters(), lr=0.01)
ModelCheckpoint.save(student, opt, epoch=1, loss=1.0, accuracy=0.5, filepath=path)
info = ModelCheckpoint.load(path, student, device='cpu')
print(f'Checkpoint roundtrip OK: epoch={info[\"epoch\"]}')
os.unlink(path)

print('Phase 2 validation PASSED')
"
```

---

## Phase 3: Knowledge Distillation

**Goal:** KD loss functions work, teacher-student forward pass integrated.
**Environment:** Local CPU.
**Estimated effort:** 1–2 days.

### Files to Create

#### 3.1 `distillation/distillation_loss.py`
Standard KD loss (required for all training).

```
class KnowledgeDistillationLoss(torch.nn.Module)
    __init__(temperature=4.0, alpha=0.5, reduction='mean')
        - temperature T: scales logits before softmax
        - alpha: weight on CE loss (1-alpha on KD loss)

    forward(
        student_logits: Tensor[B, C],
        hard_targets: Tensor[B],
        teacher_logits: Tensor[B, C]
    ) -> Tensor (scalar)
        Formula:
            ce_loss = F.cross_entropy(student_logits, hard_targets)
            s_soft = F.log_softmax(student_logits / T, dim=1)
            t_soft = F.softmax(teacher_logits / T, dim=1)
            kl_loss = F.kl_div(s_soft, t_soft, reduction='batchmean')
            L = alpha * ce_loss + (1 - alpha) * T^2 * kl_loss
        - When alpha=1.0: pure CE loss (use to disable KD)
```

**Important:** Use `F.log_softmax` + `F.kl_div(reduction='batchmean')` — NOT `F.kl_div` on softmax directly (numerically unstable).

#### 3.2 `distillation/adaptive_kd_loss.py`
Adaptive KD loss (optional ablation — implement but mark as optional).

```
class AdaptiveKDLoss(KnowledgeDistillationLoss)
    forward(student_logits, hard_targets, teacher_logits) -> Tensor (scalar)
        Formula:
            teacher_probs = F.softmax(teacher_logits, dim=1)
            H = -sum(p * log(p + 1e-8), dim=1)          # entropy (B,)
            lambda_w = 1 - H / log(num_classes)           # confidence (B,)
            # Standard KL but weighted per-sample
            s_soft = F.log_softmax(student_logits / T, dim=1)
            t_soft = F.softmax(teacher_logits / T, dim=1)
            kl_per_sample = F.kl_div(s_soft, t_soft, reduction='none').sum(dim=1)
            weighted_kl = (lambda_w * kl_per_sample).mean()
            ce_loss = F.cross_entropy(student_logits, hard_targets)
            L = alpha * ce_loss + (1-alpha) * T^2 * weighted_kl
```

#### 3.3 `distillation/teacher_student_integration.py`
Convenience wrapper for joint forward pass.

```
class TeacherStudentPair:
    __init__(teacher, student, kd_loss_fn, device)
        - teacher: frozen during forward (eval mode, no_grad)
        - student: trains normally

    forward(
        batch_x: Tensor[B, 3, 224, 224],
        batch_y: Tensor[B]
    ) -> tuple[Tensor, Tensor, Tensor]
        - Returns: (student_logits, teacher_logits, loss)
        - teacher: torch.no_grad() context
        - student: normal forward

    set_teacher_eval() -> None
        - teacher.eval(); for p in teacher.parameters(): p.requires_grad = False
```

### Phase 3 Validation Test
```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch
from distillation.distillation_loss import KnowledgeDistillationLoss
from distillation.adaptive_kd_loss import AdaptiveKDLoss

B, C = 4, 37
s = torch.randn(B, C, requires_grad=True)
t = torch.randn(B, C)
y = torch.randint(0, C, (B,))

# Standard KD
kd = KnowledgeDistillationLoss(temperature=4.0, alpha=0.5)
loss = kd(s, y, t)
loss.backward()
print(f'KD loss: {loss.item():.4f}, grad norm: {s.grad.norm():.4f}')
assert s.grad is not None

# Disable KD (alpha=1.0 → pure CE)
kd_ce = KnowledgeDistillationLoss(temperature=4.0, alpha=1.0)
loss_ce = kd_ce(s.detach().requires_grad_(True), y, t)
print(f'CE-only loss: {loss_ce.item():.4f}')

# Adaptive KD
akd = AdaptiveKDLoss(temperature=4.0, alpha=0.5)
loss_a = akd(s.detach().requires_grad_(True), y, t)
print(f'Adaptive KD loss: {loss_a.item():.4f}')

print('Phase 3 validation PASSED')
"
```

---

## Phase 4: Federated Learning Engine

**Goal:** FedAvg + FedProx servers, clients with local training, multi-round orchestration all working. This is the core of the project.
**Environment:** Local CPU (sample subset, 5 rounds to test). Full training on cloud.
**Estimated effort:** 6–8 days.

### Files to Create

#### 4.1 `core/federated_server.py`
FedAvg and FedProx aggregation servers.

```
@dataclass
class AggregationResult:
    global_weights: dict[str, Tensor]
    num_clients: int
    aggregation_time: float

class FederatedServer (ABC)
    __init__(global_model, num_clients=10, device='cpu')

    @abstractmethod
    aggregate(
        client_weights: list[dict[str, Tensor]],
        client_sizes: list[int]
    ) -> AggregationResult

    select_clients(round_num: int) -> list[int]
        - Returns list(range(num_clients)) — all clients in v1

    broadcast(self) -> dict[str, Tensor]
        - Returns copy of global model state_dict

class FedAvgServer(FederatedServer)
    aggregate(client_weights, client_sizes) -> AggregationResult
        - Weighted average: w_{t+1} = Σ (n_k / N) * w_k
        - n_k = client_sizes[k], N = sum(client_sizes)
        - Update self.global_model.load_state_dict(aggregated)

class FedProxServer(FederatedServer)
    __init__(..., mu=0.01)
    aggregate(client_weights, client_sizes) -> AggregationResult
        - Same weighted average as FedAvg for aggregation step
        - NOTE: The proximal penalty is applied CLIENT-SIDE during local_train
          (the server receives and aggregates normally)
        - Store self.global_weights for client proximal term reference
```

**Implementation note on FedProx:** FedProx modifies the client's LOCAL loss function:
```
L_prox = L(w) + (mu/2) * ||w - w_global||^2
```
The server aggregation is identical to FedAvg. The mu parameter must be passed to each client.

#### 4.2 `core/federated_client.py`
Client local training with KD and optional FedProx proximal term.

```
@dataclass
class ClientTrainResult:
    client_id: int
    local_loss: float
    local_accuracy: float
    num_epochs: int
    num_samples: int
    update_size_mb: float
    training_time: float
    model_weights: dict[str, Tensor]   # weights to upload

class FederatedClient:
    __init__(
        client_id: int,
        train_dataset: Dataset,
        eval_dataset: Dataset,         # small local eval set (~50 imgs)
        student_model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        config: dict,
        device: str = 'cpu'
    )
        - kd_loss = KnowledgeDistillationLoss(T, alpha) or AdaptiveKDLoss
        - kd_enabled = config['knowledge_distillation']['enabled']
        - fedprox_mu = config['federated_learning']['fedprox_mu']

    local_train(
        global_weights: dict[str, Tensor],
        num_epochs: int = 5,
        use_fedprox: bool = False
    ) -> ClientTrainResult
        1. self.student.load_state_dict(copy.deepcopy(global_weights))
        2. optimizer = SGD(lr, momentum)
        3. For each epoch:
            For each batch (size 32):
                if kd_enabled:
                    with no_grad: t_logits = teacher(x)
                    s_logits = student(x)
                    loss = kd_loss(s_logits, y, t_logits)
                else:
                    loss = CE(student(x), y)
                if use_fedprox:
                    prox = (fedprox_mu/2) * sum(
                        ||w - w_global||^2 for w, w_global in zip(
                            student.parameters(), global_model_params
                        )
                    )
                    loss = loss + prox
                loss.backward(); optimizer.step()
        4. Return ClientTrainResult with updated weights

    evaluate_local() -> dict[str, float]
        - Evaluate student on self.eval_dataset
        - Returns: {'accuracy': float, 'loss': float}

    get_model_weights() -> dict[str, Tensor]
        - Returns copy of student state_dict

    get_upload_size_mb() -> float
        - Returns model_size_mb(student)
```

#### 4.3 `core/communication_tracker.py`
Log communication costs per round.

```
class CommunicationTracker:
    __init__(num_clients: int, model_size_mb: float)

    log_round(round_num: int, client_ids: list[int]) -> None
        - Compute: upload_mb = num_selected * model_size_mb
        - Append row to self._log list

    get_summary() -> dict
        - total_upload_mb: total across all rounds
        - per_client_mb: per client estimate
        - time_2mbps_hours: total_upload_mb / (2*1024/8) / 3600
        - time_estimates: {0.5, 1, 2, 5 Mbps}

    save(output_path: Path) -> None
        - Write log as CSV: round, num_clients, upload_mb, cumulative_mb
```

#### 4.4 `core/federated_training.py`
Multi-round orchestration — the main FL training loop.

```
@dataclass
class FederatedTrainConfig:
    algorithm: str          # 'fedavg' | 'fedprox'
    num_rounds: int         # 100
    num_clients: int        # 10
    local_epochs: int       # 5
    batch_size: int         # 32
    learning_rate: float    # 0.01
    use_kd: bool
    iid_mode: bool
    seed: int
    val_every_n_rounds: int # 5

class FederatedTrainer:
    __init__(
        config: FederatedTrainConfig,
        server: FederatedServer,
        clients: list[FederatedClient],
        target_val_loader: DataLoader,    # PlantDoc val set
        source_val_loader: DataLoader,    # PlantVillage val set
        results_dir: Path,
        comm_tracker: CommunicationTracker
    )

    run() -> dict
        Main loop (T rounds):
        FOR round_num in range(config.num_rounds):
            1. Select clients: ids = server.select_clients(round_num)
            2. Broadcast: global_weights = server.broadcast()
            3. Local train: for each client_id in ids:
                   result = clients[client_id].local_train(
                       global_weights,
                       num_epochs=config.local_epochs,
                       use_fedprox=(config.algorithm == 'fedprox')
                   )
                   client_results.append(result)
            4. Aggregate: server.aggregate(
                   [r.model_weights for r in client_results],
                   [r.num_samples for r in client_results]
               )
            5. Track comm: comm_tracker.log_round(round_num, ids)
            6. Every val_every_n_rounds:
                   metrics = self.evaluate()   # source + target
                   save_checkpoint if best_target_acc improved
            7. Log: append_csv_row(federated_log.csv, row)
        Return: history dict

    evaluate() -> dict[str, float]
        - Evaluate server.global_model on both loaders
        - Returns: {source_acc, source_f1, target_acc, target_f1}

    save_checkpoint(name: str) -> None

    log_round(round_num, client_results, eval_metrics) -> None
        - Writes to federated_log.csv
        - Columns: round, mean_train_loss, mean_train_acc, target_acc, target_f1, source_acc

@staticmethod
def build_trainer_from_config(config: dict, results_dir: Path) -> FederatedTrainer
    - Complete setup: loads data, creates models, builds clients and server
    - Single entry point for running an experiment
    - Handles both IID and non-IID splits based on config
    - Handles FedAvg vs FedProx
    - Returns ready-to-run FederatedTrainer
```

#### 4.5 `core/aggregation_strategies.py`
Standalone aggregation functions (used by server classes).

```python
def fedavg_aggregate(
    client_weights: list[dict[str, Tensor]],
    client_sizes: list[int]
) -> dict[str, Tensor]:
    """Weighted average of model weights."""
    ...

def fedprox_aggregate(
    client_weights: list[dict[str, Tensor]],
    client_sizes: list[int],
    global_weights: dict[str, Tensor],
    mu: float
) -> dict[str, Tensor]:
    """FedProx aggregation (same as FedAvg at server; proximal term is client-side)."""
    ...
```

### Phase 4 Validation Test
```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch
from config.config_loader import load_config
from core.federated_training import FederatedTrainer, FederatedTrainConfig, build_trainer_from_config
from pathlib import Path

cfg = load_config('config/config.yaml')
# Override for quick test
cfg['federated_learning']['num_rounds'] = 2
cfg['federated_learning']['local_epochs'] = 1
cfg['federated_learning']['num_clients'] = 2
cfg['federated_learning']['batch_size'] = 4
cfg['environment']['device'] = 'cpu'

results_dir = Path('/tmp/test_fl_run')
trainer = build_trainer_from_config(cfg, results_dir)
history = trainer.run()

print(f'Rounds completed: {len(history[\"round\"])}')
print(f'Final target acc: {history[\"target_acc\"][-1]:.4f}')
print('Phase 4 validation PASSED')
"
```

---

## Phase 5: Training Baselines

**Goal:** Run the 3 required non-FL baselines (centralized, local-only, teacher training). These set the upper/lower bounds.
**Environment:** Cloud GPU (Kaggle preferred). Do NOT run on local CPU with full dataset.
**Estimated effort:** 2–3 days coding + GPU training time.

### Files to Create

#### 5.1 `scripts/train_baseline_centralized.py`
Train a single centralized model on full PlantVillage → evaluate on PlantDoc.
This is the **upper bound baseline**.

**What it does:**
```
1. Load config + set seeds
2. Load PlantVillage (full, 47,394 images), stratified 60/20/20 split
3. Load teacher (ViT-Base) and student (MobileNetV3-Small)
4. Train teacher on PlantVillage train set (SGD, 100 epochs)
5. Train student via KD from teacher on PlantVillage train set (100 epochs)
6. Evaluate: source accuracy (PV val), target accuracy (PlantDoc test)
7. Save: results/baselines/centralized/final_metrics.json, model_teacher.pt, model_student.pt
```

**CLI:** `python scripts/train_baseline_centralized.py --config config/config.yaml`

#### 5.2 `scripts/train_baseline_local.py`
Train one model per client on local PlantDoc data only (no collaboration).
This is the **lower bound baseline**.

**What it does:**
```
1. Load PlantDoc (non-IID split into 10 clients)
2. For each client: train MobileNetV3-Small from scratch on local data (50 epochs)
3. Evaluate each client model on PlantDoc test set
4. Report: mean ± std accuracy across clients
5. Save: results/baselines/local_only/per_client_metrics.json
```

**CLI:** `python scripts/train_baseline_local.py --config config/config.yaml`

#### 5.3 `scripts/train_federated.py`
Main entry point for federated training. Wraps `build_trainer_from_config`.

**CLI:**
```bash
python scripts/train_federated.py \
    --config config/config.yaml \
    --algorithm fedprox \
    --iid false \
    --use_kd true \
    --experiment_name fedprox_noniid_kd
```

**What it does:**
```
1. Parse CLI args (override config values from command line)
2. Setup: load config, set seeds, create results_dir, save config copy
3. Log environment metadata
4. Build trainer: build_trainer_from_config(cfg, results_dir)
5. Run: history = trainer.run()
6. Save: final_metrics.json, communication_log.csv, model_best.pt
7. Print summary table
```

#### 5.4 `experiments/experiment_config.py`
ExperimentConfig dataclass for batch experiment management.

```python
@dataclass
class ExperimentConfig:
    name: str
    algorithm: str          # 'fedavg' | 'fedprox'
    iid_mode: bool
    use_kd: bool
    use_adaptive_kd: bool = False
    num_rounds: int = 100
    local_epochs: int = 5
    seed: int = 42
    notes: str = ''

# Pre-defined experiment set (all 6 required experiments)
EXPERIMENT_SUITE: list[ExperimentConfig] = [
    ExperimentConfig('fedavg_iid_nokd',       'fedavg',  True,  False),
    ExperimentConfig('fedavg_noniid_nokd',     'fedavg',  False, False),
    ExperimentConfig('fedprox_noniid_nokd',    'fedprox', False, False),
    ExperimentConfig('fedavg_iid_kd',          'fedavg',  True,  True),
    ExperimentConfig('fedavg_noniid_kd',       'fedavg',  False, True),
    ExperimentConfig('fedprox_noniid_kd',      'fedprox', False, True),
]
```

#### 5.5 `experiments/experiment_manager.py`
Run multiple experiments sequentially from the EXPERIMENT_SUITE.

```
class ExperimentRunner:
    __init__(base_config: dict, results_root: Path)

    run_experiment(exp_config: ExperimentConfig) -> dict
        - Override base_config with exp_config settings
        - Call build_trainer_from_config
        - Run trainer
        - Save results to results_root/{exp_config.name}/

    run_batch(experiments: list[ExperimentConfig]) -> list[dict]
        - Run each experiment sequentially
        - Print summary after each
        - Return list of result dicts
```

**CLI:** `python experiments/run_experiments.py --config config/config.yaml --suite all`

#### 5.6 `experiments/run_experiments.py`
Entry point for batch experiment runs.

```python
# Usage: python experiments/run_experiments.py --suite full
#        python experiments/run_experiments.py --experiment fedprox_noniid_kd
```

### Phase 5 Validation Test (local, smoke test only)
```bash
# Quick smoke test with 1 round, sample subset
python scripts/train_federated.py \
    --config config/config.yaml \
    --algorithm fedavg \
    --iid true \
    --use_kd false \
    --num_rounds 1 \
    --local_epochs 1 \
    --experiment_name smoke_test_phase5

# Expected: completes without errors, creates results/smoke_test_phase5_*/
```

---

## Phase 6: Evaluation & Metrics

**Goal:** Cross-domain evaluation, per-class F1, confusion matrices, statistical tests.
**Environment:** Local CPU (for metric code), cloud GPU (for generating predictions).
**Estimated effort:** 3–4 days.

### Files to Create

#### 6.1 `evaluation/metrics.py`
Core metric computation functions.

```python
def compute_accuracy(predictions: list[int], targets: list[int]) -> float:
    """Top-1 accuracy."""
    ...

def compute_macro_f1(predictions: list[int], targets: list[int], num_classes: int) -> float:
    """Macro-averaged F1 score (handles class imbalance)."""
    # sklearn.metrics.f1_score(average='macro')
    ...

def compute_per_class_f1(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
    class_names: list[str]
) -> dict[str, float]:
    """Per-class F1 scores. Returns {class_name: f1_score}."""
    ...

def compute_all_metrics(
    predictions: list[int],
    targets: list[int],
    num_classes: int,
    class_names: list[str]
) -> dict:
    """Compute accuracy, macro_f1, per_class_f1 in one call."""
    ...
```

#### 6.2 `evaluation/cross_domain_eval.py`
Evaluate a model on both source and target domains.

```
class CrossDomainEvaluator:
    __init__(model, source_loader, target_loader, device, class_names)

    evaluate() -> dict
        Returns:
        {
          'source_accuracy': float,
          'source_macro_f1': float,
          'source_per_class_f1': dict[str, float],
          'target_accuracy': float,
          'target_macro_f1': float,
          'target_per_class_f1': dict[str, float],
          'domain_gap_accuracy': float,
          'domain_gap_f1': float,
        }

    evaluate_loader(loader) -> tuple[list[int], list[int]]
        - Run inference; return (all_preds, all_targets)

    @staticmethod
    evaluate_model(
        model_path: Path,
        config: dict,
        results_dir: Path
    ) -> dict
        - Load model, create loaders, evaluate, save results
        - Convenience for standalone evaluation
```

#### 6.3 `evaluation/confusion_matrix.py`
Confusion matrix computation and visualization.

```python
def compute_confusion_matrix(
    predictions: list[int],
    targets: list[int],
    num_classes: int
) -> np.ndarray:   # (C, C) matrix
    ...

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
    figsize: tuple = (20, 20)
) -> None:
    # seaborn heatmap, saved as PNG
    ...

def get_most_confused_pairs(
    cm: np.ndarray,
    class_names: list[str],
    top_k: int = 10
) -> list[tuple[str, str, int]]:
    # Returns top-k (class_a, class_b, count) most confused pairs
    ...
```

#### 6.4 `evaluation/statistical_analysis.py`
Statistical significance tests.

```python
def compute_confidence_interval(
    scores: list[float],
    confidence: float = 0.95
) -> tuple[float, float]:
    """Returns (lower, upper) bounds of confidence interval."""
    ...

def paired_t_test(
    preds_a: list[int],
    preds_b: list[int],
    targets: list[int]
) -> tuple[float, float]:
    """Paired t-test. Returns (t_statistic, p_value)."""
    ...

def mcnemar_test(
    preds_a: list[int],
    preds_b: list[int],
    targets: list[int]
) -> tuple[float, float]:
    """McNemar test for paired nominal data. Returns (statistic, p_value)."""
    ...

def compare_methods(
    results_dir: Path,
    method_names: list[str],
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Load predictions from results_dir, run pairwise tests,
    apply Bonferroni correction, return DataFrame.
    """
    ...
```

#### 6.5 `evaluation/analysis_utils.py`
Helper functions for analysis.

```python
def compute_per_crop_summary(per_class_f1: dict, class_to_crop: dict) -> dict:
    """Aggregate per-class F1 to per-crop level (e.g., avg over Apple classes)."""
    ...

def format_results_table(results: list[dict]) -> pd.DataFrame:
    """Convert list of experiment result dicts to formatted DataFrame."""
    ...

def compute_domain_gap_analysis(results: list[dict]) -> dict:
    """Compute source F1, target F1, and domain gap Δ per method."""
    ...
```

#### 6.6 `scripts/evaluate_model.py`
Standalone evaluation script for a saved checkpoint.

```bash
# Usage:
python scripts/evaluate_model.py \
    --checkpoint results/fedprox_noniid_kd_2026-05-10/model_best.pt \
    --config config/config.yaml \
    --output results/eval_fedprox_best/
```

**What it does:**
```
1. Load checkpoint
2. Evaluate on PlantVillage val (source) and PlantDoc test (target)
3. Compute: accuracy, macro-F1, per-class F1
4. Generate confusion matrices
5. Save all to output directory
```

#### 6.7 `scripts/generate_results_table.py`
Aggregate results from all experiments into a summary table.

```bash
python scripts/generate_results_table.py --results_root ./results/ --output results/summary_table.csv
```

**Output columns:** Method | Source Macro-F1 | Target Macro-F1 | Domain Gap | Model Size (MB) | Comm/Round (MB) | Total Comm (MB) | Latency (ms)

### Phase 6 Validation Test
```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch
from evaluation.metrics import compute_accuracy, compute_macro_f1, compute_per_class_f1
from data.class_mapping import PLANTVILLAGE_CLASSES
import random

random.seed(42)
n = 100
C = 37
preds = [random.randint(0, C-1) for _ in range(n)]
targets = [random.randint(0, C-1) for _ in range(n)]

acc = compute_accuracy(preds, targets)
f1 = compute_macro_f1(preds, targets, C)
per_class = compute_per_class_f1(preds, targets, C, PLANTVILLAGE_CLASSES)

print(f'Accuracy: {acc:.4f}')
print(f'Macro-F1: {f1:.4f}')
print(f'Per-class F1 (first 3): {dict(list(per_class.items())[:3])}')
print('Phase 6 validation PASSED')
"
```

---

## Phase 7: Edge Optimization & Export

**Goal:** Quantize student model to INT8, export to TFLite format, validate output.
**Environment:** Local CPU for code; cloud or local for TFLite export.
**Estimated effort:** 3–4 days.

### Files to Create

#### 7.1 `optimization/quantizer.py`
Post-training quantization (PyTorch dynamic quantization → ONNX → TFLite INT8).

```
class ModelQuantizer:
    __init__(model: torch.nn.Module, config: dict)

    quantize_dynamic(output_path: Path) -> Path
        - Apply PyTorch dynamic INT8 quantization
        - torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        - Save to output_path
        - Return path

    export_onnx(output_path: Path, input_shape=(1,3,224,224)) -> Path
        - torch.onnx.export(model, dummy_input, output_path, ...)
        - Verify with onnx.checker.check_model
        - Return path

    get_calibration_dataset(
        data_root: Path,
        num_samples: int = 500,
        seed: int = 42
    ) -> DataLoader
        - Sample 500 random images from PlantVillage for calibration
```

#### 7.2 `optimization/optimization_utils.py`
Helper functions for optimization module.

```python
def compare_model_outputs(
    model_fp32: torch.nn.Module,
    model_int8: torch.nn.Module,
    test_loader: DataLoader,
    device: str
) -> dict:
    """Compare FP32 vs INT8 accuracy. Returns accuracy drop, size reduction."""
    ...

def get_model_file_size_mb(path: Path) -> float: ...

def estimate_speedup(fp32_latency_ms: float, int8_latency_ms: float) -> float:
    """Returns speedup factor."""
    ...
```

#### 7.3 `deployment/export_tflite.py`
PyTorch → ONNX → TensorFlow → TFLite export pipeline.

```
class TFLiteExporter:
    @staticmethod
    export(
        pytorch_model_path: Path,
        output_dir: Path,
        input_shape: tuple = (1, 3, 224, 224),
        quantize_int8: bool = True,
        calibration_data_path: Path = None
    ) -> dict[str, Path]
        Pipeline:
        1. Load PyTorch model
        2. Export to ONNX: model.pt → model.onnx
           torch.onnx.export(model, dummy, path, opset_version=12, ...)
        3. Convert ONNX → TensorFlow:
           onnx2tf.convert(input_onnx=onnx_path, output_folder_path=tf_dir)
        4. Convert TF → TFLite FP32:
           converter = tf.lite.TFLiteConverter.from_saved_model(tf_dir)
           converter.save(fp32_tflite_path)
        5. Convert TF → TFLite INT8:
           converter.optimizations = [tf.lite.Optimize.DEFAULT]
           if calibration_data: set representative_dataset_gen
           converter.save(int8_tflite_path)
        6. Validate: load both .tflite files and run dummy inference
        Returns: {'fp32': fp32_tflite_path, 'int8': int8_tflite_path}

    @staticmethod
    validate_tflite(tflite_path: Path, input_shape: tuple) -> bool
        - Load with tf.lite.Interpreter
        - Run dummy inference
        - Return True if successful
```

#### 7.4 `deployment/edge_benchmarking.py`
CPU benchmark (primary for local dev) and ADB device benchmark setup.

```
class CPUBenchmark:
    @staticmethod
    benchmark(
        tflite_path: Path,
        input_shape: tuple = (1, 224, 224, 3),
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> dict
        - Load tflite interpreter
        - Warmup: run warmup_runs times (discarded)
        - Measure: run num_runs times with time.perf_counter()
        - Compute: mean_ms, median_ms, p95_ms, std_ms
        - Also track peak memory via tracemalloc
        - Returns: {mean_ms, median_ms, p95_ms, std_ms, peak_mem_mb, fps}

class ADBBenchmark:
    """For Samsung Galaxy A31. Requires ADB + device connected via USB."""
    @staticmethod
    is_device_connected() -> bool
        - Check: subprocess.run(['adb', 'devices'])

    @staticmethod
    push_model(tflite_path: Path, device_path: str) -> bool
        - adb push tflite_path device_path

    @staticmethod
    run_benchmark_tool(
        device_path: str,
        num_runs: int = 100,
        num_threads: int = 4
    ) -> dict
        - Run: adb shell /data/local/tmp/benchmark_model
                 --graph={device_path}
                 --num_runs={num_runs}
                 --num_threads={num_threads}
        - Parse output: extract median latency, memory stats
        - Returns: {median_ms, p95_ms, peak_mem_mb, num_threads, device_info}
```

#### 7.5 `deployment/preprocessing.py`
Inference preprocessing pipeline (to match training transforms).

```python
def preprocess_image(
    image_path: str,
    input_size: tuple = (224, 224),
    mean: list = [0.485, 0.456, 0.406],
    std: list = [0.229, 0.224, 0.225],
    return_numpy: bool = True
) -> np.ndarray:
    """
    Load and preprocess a single image for inference.
    Returns: (1, 224, 224, 3) float32 numpy array (TFLite input format)
    """
    ...

def postprocess_output(logits: np.ndarray, class_names: list[str]) -> dict:
    """Convert model output to class prediction."""
    ...
```

#### 7.6 `deployment/inference.py`
Example inference code using the exported TFLite model.

```python
def run_inference(
    image_path: str,
    model_path: str = "deployment/model_student_int8.tflite",
    class_names: list[str] = None
) -> dict:
    """
    Run inference on a single image using TFLite model.
    Returns: {'class': str, 'confidence': float, 'all_scores': list}
    """
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    # ... preprocess, run, postprocess
    ...
```

#### 7.7 `scripts/export_and_benchmark.py`
CLI for the full export + benchmark pipeline.

```bash
python scripts/export_and_benchmark.py \
    --checkpoint results/fedprox_noniid_kd_*/model_best.pt \
    --config config/config.yaml \
    --output results/deployment/ \
    --benchmark cpu    # or 'device' if Galaxy A31 connected
```

**What it does:**
1. Load best checkpoint
2. Export to ONNX + TFLite FP32 + TFLite INT8
3. Run CPU benchmark (100 runs)
4. Optionally run device benchmark via ADB
5. Save: `results/deployment/benchmark_report.json`, model files

### Phase 7 Validation Test
```bash
python -c "
import sys; sys.path.insert(0, '.')
import torch, time
from pathlib import Path
from models.model_factory import get_student
from config.config_loader import load_config

cfg = load_config('config/config.yaml')
student = get_student(cfg)

# Test ONNX export
import tempfile
from optimization.quantizer import ModelQuantizer
with tempfile.TemporaryDirectory() as tmpdir:
    onnx_path = Path(tmpdir) / 'student.onnx'
    qz = ModelQuantizer(student, cfg)
    out = qz.export_onnx(onnx_path)
    print(f'ONNX export OK: {out.stat().st_size / 1e6:.1f} MB')

print('Phase 7 validation PASSED (ONNX only; TFLite requires TF install)')
"
```

---

## Phase 8: Experiment Orchestration & Visualization

**Goal:** Run all 6 required experiments, generate results table and plots.
**Environment:** Cloud GPU for training; local CPU for generating tables/plots.
**Estimated effort:** 2–3 days coding + GPU training time for all 6 experiments.

### Files to Create

#### 8.1 `experiments/configs/` — YAML files for each experiment
Create one YAML per experiment. These override `config/config.yaml` values.

```
experiments/configs/baseline_fedavg_iid.yaml
experiments/configs/baseline_fedavg_noniid.yaml
experiments/configs/baseline_fedprox_noniid.yaml
experiments/configs/full_fedavg_kd_iid.yaml
experiments/configs/full_fedavg_kd_noniid.yaml
experiments/configs/full_fedprox_kd_noniid.yaml
```

**Example (`full_fedprox_kd_noniid.yaml`):**
```yaml
experiment:
  name: "fedprox_noniid_kd"
  notes: "Full method: FedProx + KD, non-IID Dirichlet(0.1)"

federated_learning:
  algorithm: "fedprox"
  iid_mode: false
  num_rounds: 100
  local_epochs: 5

knowledge_distillation:
  enabled: true
  temperature: 4.0
  alpha: 0.5
  adaptive: false
```

#### 8.2 `utils/visualization.py`
Plotting utilities for all result figures.

```python
def plot_convergence_curves(
    histories: dict[str, list[float]],   # {method_name: [acc_per_round]}
    output_path: Path,
    title: str = "FL Convergence (Target Domain)"
) -> None:
    """Line plot: round vs target accuracy for each method."""
    ...

def plot_domain_gap_by_crop(
    per_crop_results: dict,
    output_path: Path
) -> None:
    """Bar chart: per-crop domain gap (source F1 - target F1)."""
    ...

def plot_client_accuracy_timeline(
    client_logs_dir: Path,
    output_path: Path
) -> None:
    """Multi-line plot: per-client accuracy over rounds."""
    ...

def plot_accuracy_vs_model_size(
    results: list[dict],
    output_path: Path
) -> None:
    """Scatter: model size (MB) vs target F1."""
    ...

def plot_communication_efficiency(
    comm_log_path: Path,
    output_path: Path
) -> None:
    """Line: cumulative communication cost vs rounds."""
    ...
```

#### 8.3 `scripts/visualize_results.py`
Generate all figures from saved experiment results.

```bash
python scripts/visualize_results.py \
    --results_root ./results/ \
    --output ./results/figures/
```

#### 8.4 Ablation configuration files (create in `experiments/configs/`)

```
ablation_kd_temperature_T2.yaml    # T=2
ablation_kd_temperature_T8.yaml    # T=8
ablation_kd_temperature_T16.yaml   # T=16
ablation_iid_vs_noniid_fedavg.yaml
ablation_adaptive_kd.yaml          # optional
```

### Phase 8 Validation Test
After running experiments on cloud:
```bash
python scripts/generate_results_table.py \
    --results_root ./results/ \
    --output ./results/summary_table.csv

python scripts/visualize_results.py \
    --results_root ./results/ \
    --output ./results/figures/

ls results/figures/   # should show: convergence_curves.png, domain_gap.png, etc.
```

---

## Phase 9: Deployment & Benchmarking

**Goal:** Deploy INT8 model, run on Samsung Galaxy A31 (or CPU fallback), write deployment docs.
**Environment:** Local + Android device (Galaxy A31) via ADB.
**Estimated effort:** 2–3 days.

### Files to Create

#### 9.1 `deployment/deployment_utils.py`
Utilities for deployment package creation.

```python
def create_deployment_package(
    tflite_path: Path,
    output_dir: Path,
    class_names: list[str],
    benchmark_results: dict
) -> Path:
    """
    Create a deployment-ready zip package with:
    - model_student_int8.tflite
    - preprocessing.py
    - inference.py
    - class_names.json
    - model_metadata.json (input/output specs, preprocessing, expected latency)
    - requirements_edge.txt
    Returns path to .zip file.
    """
    ...
```

#### 9.2 `deployment/benchmarking_utils.py`
Benchmark result parsing and reporting.

```python
def parse_benchmark_output(raw_output: str) -> dict:
    """Parse TFLite benchmark_model tool stdout."""
    ...

def format_benchmark_report(results: dict, device_info: dict) -> str:
    """Human-readable benchmark report string."""
    ...

def save_benchmark_report(results: dict, output_path: Path) -> None: ...
```

#### 9.3 `README_DEPLOYMENT.md`
Android deployment guide. Include:
- Prerequisites (ADB, Android 10+, TFLite runtime)
- How to push model to device
- How to run benchmark_model tool
- Integration guide for Android apps (Java/Kotlin snippet)
- Expected latency (FP32 vs INT8)
- Troubleshooting

### Phase 9 Validation Test
```bash
# Check TFLite model runs (CPU fallback)
python -c "
from deployment.edge_benchmarking import CPUBenchmark
from pathlib import Path

# Assumes TFLite model was exported in Phase 7
tflite_path = Path('results/deployment/model_student_int8.tflite')
if tflite_path.exists():
    results = CPUBenchmark.benchmark(tflite_path, num_runs=10)
    print(f'CPU benchmark: {results[\"median_ms\"]:.1f} ms median')
else:
    print('TFLite model not found — run Phase 7 export first')
"
```

---

## Phase 10: Optional Ablations & Polish

**Goal:** Adaptive KD ablation, additional analysis, W&B integration (optional), paper-ready results.
**Environment:** Cloud GPU.
**Estimated effort:** 5–10 days (optional, based on time).

### Files to Create (Optional)

#### 10.1 `notebooks/EDA_plantvillage.ipynb`
Exploratory data analysis:
- Class distribution bar chart
- Sample images per class (grid)
- Image size distribution
- Augmentation effect visualization

#### 10.2 `notebooks/EDA_plantdoc.ipynb`
- PlantDoc class distribution vs PlantVillage
- Cross-domain comparison sample images
- Non-IID split visualization (Dirichlet client distributions)

#### 10.3 `notebooks/results_analysis.ipynb`
- Load all experiment results
- Generate all figures for paper
- Statistical significance summary
- Trade-off scatter plots

#### 10.4 Adaptive KD ablation
- Run `experiments/configs/ablation_adaptive_kd.yaml`
- Compare: FedProx+KD vs FedProx+AdaptiveKD on target F1
- Add AdaptiveKD row to results table

#### 10.5 Top-K gradient sparsity ablation (if time permits)
- Implement `core/gradient_compression.py` (Top-K mask)
- Run: 10%, 50% sparsity with FedProx+KD
- Report: accuracy vs communication reduction

#### 10.6 `optimization/pruning.py` (if INT8 alone misses latency target)
```
def prune_channels(model, sparsity: float = 0.3) -> torch.nn.Module:
    """L1-norm channel pruning. Returns pruned model."""
    ...
```

### Phase 10 Validation Test
```
Run ablation experiments, check they complete without errors and produce valid metrics files.
```

---

## Unit Tests

Create after each phase. Place in `tests/`.

| Test File | Tests | Create After Phase |
|-----------|-------|-------------------|
| `tests/test_config.py` | Config load/validate, path resolution | 0 |
| `tests/test_data_loader.py` | Dataset load, split, augmentation | 1 |
| `tests/test_class_mapping.py` | Label mappings, excluded classes | 1 |
| `tests/test_models.py` | Forward pass shapes, checkpoint roundtrip | 2 |
| `tests/test_kd_loss.py` | Loss values, gradients, edge cases | 3 |
| `tests/test_federated_server.py` | FedAvg/FedProx aggregation correctness | 4 |
| `tests/test_federated_client.py` | Local train, FedProx proximal term | 4 |
| `tests/test_metrics.py` | Accuracy, F1, confusion matrix | 6 |
| `tests/test_quantization.py` | Export + validate ONNX | 7 |

**Run all tests:**
```bash
python -m pytest tests/ -v
```

---

## Quick Reference: All Files by Module

| Phase | File | Status |
|-------|------|--------|
| **0** | `config/config.yaml` | ☐ |
| **0** | `config/config_loader.py` | ☐ |
| **0** | `utils/exceptions.py` | ☐ |
| **0** | `utils/logging_utils.py` | ☐ |
| **0** | `utils/reproducibility.py` | ☐ |
| **0** | `utils/results_manager.py` | ☐ |
| **0** | `utils/helpers.py` | ☐ |
| **0** | `requirements.txt` | ☐ |
| **0** | `requirements_edge.txt` | ☐ |
| **0** | `.gitignore` | ☐ |
| **0** | All `__init__.py` files | ☐ |
| **1** | `scripts/create_sample_subset.py` | ☐ |
| **1** | `data/class_mapping.py` | ☐ |
| **1** | `data/dataset_loaders.py` | ☐ |
| **1** | `data/data_splitter.py` | ☐ |
| **1** | `data/augmentation.py` | ☐ |
| **1** | `data/data_utils.py` | ☐ |
| **1** | `data/plantvillage_metadata.json` | ☐ |
| **1** | `data/plantdoc_metadata.json` | ☐ |
| **2** | `models/teacher_vit.py` | ☐ |
| **2** | `models/student_mobilenet.py` | ☐ |
| **2** | `models/model_factory.py` | ☐ |
| **2** | `models/model_utils.py` | ☐ |
| **2** | `models/model_registry.py` | ☐ |
| **3** | `distillation/distillation_loss.py` | ☐ |
| **3** | `distillation/adaptive_kd_loss.py` | ☐ |
| **3** | `distillation/teacher_student_integration.py` | ☐ |
| **4** | `core/federated_server.py` | ☐ |
| **4** | `core/federated_client.py` | ☐ |
| **4** | `core/communication_tracker.py` | ☐ |
| **4** | `core/federated_training.py` | ☐ |
| **4** | `core/aggregation_strategies.py` | ☐ |
| **5** | `scripts/train_baseline_centralized.py` | ☐ |
| **5** | `scripts/train_baseline_local.py` | ☐ |
| **5** | `scripts/train_federated.py` | ☐ |
| **5** | `experiments/experiment_config.py` | ☐ |
| **5** | `experiments/experiment_manager.py` | ☐ |
| **5** | `experiments/run_experiments.py` | ☐ |
| **6** | `evaluation/metrics.py` | ☐ |
| **6** | `evaluation/cross_domain_eval.py` | ☐ |
| **6** | `evaluation/confusion_matrix.py` | ☐ |
| **6** | `evaluation/statistical_analysis.py` | ☐ |
| **6** | `evaluation/analysis_utils.py` | ☐ |
| **6** | `scripts/evaluate_model.py` | ☐ |
| **6** | `scripts/generate_results_table.py` | ☐ |
| **7** | `optimization/quantizer.py` | ☐ |
| **7** | `optimization/optimization_utils.py` | ☐ |
| **7** | `deployment/export_tflite.py` | ☐ |
| **7** | `deployment/edge_benchmarking.py` | ☐ |
| **7** | `deployment/preprocessing.py` | ☐ |
| **7** | `deployment/inference.py` | ☐ |
| **7** | `scripts/export_and_benchmark.py` | ☐ |
| **8** | `experiments/configs/*.yaml` (6 files) | ☐ |
| **8** | `utils/visualization.py` | ☐ |
| **8** | `scripts/visualize_results.py` | ☐ |
| **9** | `deployment/deployment_utils.py` | ☐ |
| **9** | `deployment/benchmarking_utils.py` | ☐ |
| **9** | `README_DEPLOYMENT.md` | ☐ |
| **10** | `notebooks/EDA_plantvillage.ipynb` | ☐ (optional) |
| **10** | `notebooks/EDA_plantdoc.ipynb` | ☐ (optional) |
| **10** | `notebooks/results_analysis.ipynb` | ☐ (optional) |
| **10** | `optimization/pruning.py` | ☐ (optional) |

---

## Environment Notes

| Task | Where to Run | Notes |
|------|-------------|-------|
| Phase 0–3 (scaffolding, models, KD) | Local CPU | Fast, no GPU needed |
| Phase 1 (create_sample_subset) | Local CPU | Need access to one full dataset copy once |
| Phase 4 (FL smoke test) | Local CPU | Sample subset, 2 rounds, 2 clients |
| Phase 5–8 (full training) | **Kaggle GPU** | Mount datasets via Kaggle "Add Data"; push code via GitHub |
| Phase 9 (device benchmark) | Galaxy A31 via ADB | `adb devices` to confirm connection |
| Plots & tables | Local CPU | Load CSV results downloaded from cloud |

**Cloud workflow:**
```
1. Push code to GitHub
2. Open Kaggle notebook → pull latest code (git clone or upload zip)
3. Add datasets: plantvillage-dataset, plantdoc-dataset
4. Run: python experiments/run_experiments.py --suite full
5. Download: results/*.csv, *.json, *.pt to local
6. Generate plots locally
```

---

## Success Criteria Checklist

Before submitting / publishing, verify all items below:

### Core Results
- [ ] FedProx+KD target macro-F1 ≥ FedAvg (no KD) by +1.5 pp on PlantDoc test
- [ ] Domain gap (source - target F1) ≥ 5 pp for centralized baseline (validates KD need)
- [ ] All 6 experiment configs produce valid `final_metrics.json`

### Model Footprint
- [ ] INT8 student model file size ≤ 10 MB (expected ~1.5 MB)
- [ ] FP32 student model file size ≈ 5.4 MB

### Edge Runtime
- [ ] Median inference latency ≤ 250 ms (Galaxy A31 or 4-core CPU baseline)
- [ ] Peak memory ≤ 100 MB during inference

### Communication
- [ ] Per-round upload = ~54 MB (10 clients × 5.4 MB) — logged in communication_log.csv
- [ ] Total over 100 rounds ≈ 5,400 MB = ~540 MB per client

### Reproducibility
- [ ] All seeds logged in metadata.json for every experiment
- [ ] Config saved with every experiment
- [ ] Data split files saved (data/splits/*.json)
- [ ] README explains how to reproduce all results from scratch

### Code Quality
- [ ] All phase validation tests pass
- [ ] Unit tests pass (pytest tests/ -v)
- [ ] No hardcoded paths (all paths from config.yaml)
- [ ] No hardcoded seeds (all from config['environment']['seed'])
