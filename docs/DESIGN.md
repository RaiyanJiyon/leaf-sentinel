# DESIGN.md: Fed-EdgeCrop System Architecture & Design (SDLC Step 3)

> **Document Version:** 1.0 (May 1, 2026)  
> **Status:** DESIGN & ARCHITECTURE PHASE  
> **Previous Step:** [FEATURE.md](FEATURE.md) (Step 2 - Requirements)  
> **Next Step:** Implementation (Step 4)

---

## Executive Summary

This document defines the system architecture, module interfaces, and design patterns for Fed-EdgeCrop. It translates [FEATURE.md](FEATURE.md) requirements into implementation-ready specifications, addressing:

- **System architecture:** Federated learning pipeline with knowledge distillation
- **Module structure:** Clear separation of concerns (data, models, FL, optimization, evaluation)
- **API contracts:** Function signatures, data structures, type hints
- **Data flow:** Request/response flows, state management
- **Technology choices:** PyTorch, TensorFlow Lite, configuration-driven approach
- **Scalability & performance:** Edge constraints, GPU utilization

---

## 1. System Architecture Overview

### 1.1 High-Level Architecture Diagram

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         FED-EDGECROP SYSTEM                               │
└───────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│  EXPERIMENT LAYER (Orchestration)                                        │
│  ├─ experiments/experiment_manager.py  → Run multiple FL configs        │
│  └─ experiments/experiment_config.yaml → Define experiment variations   │
└──────────────────┬──────────────────────────────────────────────────────┘
                   │
┌──────────────────┴──────────────────────────────────────────────────────┐
│  FEDERATED LEARNING LAYER                                               │
│  ├─ core/federated_server.py   → FedAvg & FedProx aggregation          │
│  ├─ core/federated_client.py   → Local training loop                   │
│  ├─ core/federated_training.py → Multi-round orchestration             │
│  └─ core/non_iid_sampler.py    → Dirichlet non-IID distribution        │
└──────────────────┬──────────────────────────────────────────────────────┘
                   │
    ┌──────────────┼──────────────┐
    │              │              │
┌───┴────┐  ┌──────┴──────┐  ┌────┴────────┐
│ DATA   │  │ MODEL LAYER │  │ KD LAYER    │
│ LAYER  │  │             │  │             │
└────┬───┘  └──────┬──────┘  └────┬────────┘
     │             │              │
     │      ┌──────┴──────┐       │
     │      │ OPTIMIZATION│       │
     │      │ LAYER       │       │
     │      └──────┬──────┘       │
     │             │              │
     └─────────────┼──────────────┘
                   │
        ┌──────────┴──────────┐
        │ EVALUATION LAYER    │
        │ - Metrics           │
        │ - Analysis          │
        │ - Visualization     │
        └──────────┬──────────┘
                   │
        ┌──────────┴──────────┐
        │ DEPLOYMENT LAYER    │
        │ - TFLite export     │
        │ - Benchmarking      │
        │ - Packaging         │
        └─────────────────────┘
```

---

## 2. Module Structure & Directory Organization

### 2.1 Complete Directory Tree

```
fed-edge-crop/
├── PLANNING.md                          # Step 1: Project planning
├── FEATURE.md                           # Step 2: Feature specifications
├── DESIGN.md                            # Step 3: Architecture design (this file)
│
├── config/                              # Configuration & environment
│   ├── config.yaml                      # Master config (all hyperparams)
│   └── config_loader.py                 # Config validation & loading
│
├── data/                                # Data module
│   ├── __init__.py
│   ├── dataset_loaders.py               # PlantVillage, PlantDoc loaders
│   ├── data_splitter.py                 # Train/val/test splits
│   ├── augmentation.py                  # Data augmentation pipelines
│   ├── non_iid_sampler.py               # Dirichlet sampler (moved from core)
│   ├── data_utils.py                    # Helper functions (resize, normalize)
│   ├── plantvillage_metadata.json       # Generated: class mapping, counts
│   ├── plantdoc_metadata.json           # Generated: class mapping, counts
│   └── sample_subset/                   # Local dev dataset (~500 MB)
│       ├── plantvillage/[class]/[img.jpg]
│       └── plantdoc/[class]/[img.jpg]
│
├── models/                              # Model module
│   ├── __init__.py
│   ├── teacher_vit.py                   # Vision Transformer (ViT-Base)
│   ├── student_mobilenet.py             # MobileNetV3-Small
│   ├── model_factory.py                 # Factory pattern for model creation
│   ├── model_utils.py                   # Load/save/serialize utilities
│   └── model_registry.py                # Available models registry
│
├── core/                                # Core federated learning module
│   ├── __init__.py
│   ├── federated_server.py              # FedAvg & FedProx servers
│   ├── federated_client.py              # Client training loop
│   ├── federated_training.py            # Multi-round orchestration
│   ├── communication_tracker.py         # Communication cost logging
│   └── aggregation_strategies.py        # Aggregation algorithms (FedAvg, FedProx)
│
├── distillation/                        # Knowledge distillation module
│   ├── __init__.py
│   ├── distillation_loss.py             # Standard KD loss
│   ├── adaptive_kd_loss.py              # Adaptive KD (optional)
│   └── teacher_student_integration.py   # Joint forward pass
│
├── optimization/                        # Edge optimization module
│   ├── __init__.py
│   ├── quantizer.py                     # INT8 post-training quantization
│   ├── pruning.py                       # Channel pruning (optional)
│   └── optimization_utils.py            # Helper functions
│
├── evaluation/                          # Evaluation & metrics module
│   ├── __init__.py
│   ├── cross_domain_eval.py             # Source vs target evaluation
│   ├── metrics.py                       # Accuracy, F1, per-class metrics
│   ├── statistical_analysis.py          # Confidence intervals, t-tests
│   ├── confusion_matrix.py              # Confusion matrix & visualization
│   └── analysis_utils.py                # Helper functions
│
├── deployment/                          # Deployment & benchmarking module
│   ├── __init__.py
│   ├── export_tflite.py                 # PyTorch → TFLite conversion
│   ├── edge_benchmarking.py             # Device & CPU benchmarking
│   ├── benchmarking_utils.py            # Benchmark helpers
│   ├── inference.py                     # Example inference code
│   ├── preprocessing.py                 # Inference-time preprocessing
│   └── deployment_utils.py              # Utilities for edge deployment
│
├── experiments/                         # Experiment management
│   ├── __init__.py
│   ├── experiment_manager.py            # Orchestrate multiple runs
│   ├── experiment_config.py             # ExperimentConfig dataclass
│   ├── configs/                         # Experiment configurations
│   │   ├── baseline_fedavg_iid.yaml
│   │   ├── baseline_fedavg_noniid.yaml
│   │   ├── baseline_fedprox_noniid.yaml
│   │   ├── full_fedavg_kd_iid.yaml
│   │   ├── full_fedavg_kd_noniid.yaml
│   │   ├── full_fedprox_kd_noniid.yaml
│   │   └── ablation_*.yaml
│   └── run_experiments.py               # Main entry point for batch experiments
│
├── utils/                               # Utility module
│   ├── __init__.py
│   ├── reproducibility.py               # Set seeds, log environment
│   ├── results_manager.py               # Results directory management
│   ├── logging_utils.py                 # Custom logging
│   ├── visualization.py                 # Plotting utilities
│   └── helpers.py                       # General helpers
│
├── scripts/                             # Standalone scripts
│   ├── create_sample_subset.py          # Generate local dev dataset
│   ├── train_baseline_centralized.py    # Centralized training baseline
│   ├── train_baseline_local.py          # Local-only training baseline
│   ├── train_federated.py               # Main federated training script
│   ├── evaluate_model.py                # Standalone evaluation
│   ├── export_and_benchmark.py          # Export to TFLite + benchmark
│   ├── generate_results_table.py        # Aggregate results into tables
│   └── visualize_results.py             # Generate plots
│
├── results/                             # Output directory (generated at runtime)
│   └── {experiment_name}_{timestamp}/
│       ├── config_used.yaml
│       ├── metadata.json
│       ├── federated_log.csv
│       ├── final_metrics.json
│       ├── model_best.pt
│       ├── model_latest.pt
│       ├── confusion_matrix.png
│       └── visualizations/
│
├── tests/                               # Unit tests (optional for v1)
│   ├── test_data_loader.py
│   ├── test_models.py
│   ├── test_federated_server.py
│   └── test_kd_loss.py
│
├── notebooks/                           # Jupyter notebooks (optional)
│   ├── EDA_plantvillage.ipynb           # Data exploration
│   ├── EDA_plantdoc.ipynb
│   └── results_analysis.ipynb
│
├── requirements.txt                     # Python dependencies
├── requirements_edge.txt                # Minimal deps for edge inference
├── .gitignore                           # Git ignore rules
├── README.md                            # Project setup & usage
├── README_DEPLOYMENT.md                 # Deployment guide
└── setup.py                             # Package setup (optional)
```

---

## 3. Core Module Specifications & API Contracts

### 3.1 Data Module (`data/`)

#### **Module: `dataset_loaders.py`**

```python
# Type hints & dataclasses
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import torch
from PIL import Image

@dataclass
class DatasetMetadata:
    """Metadata for a dataset."""
    name: str
    root_path: Path
    num_classes: int
    num_images: int
    class_names: List[str]
    class_counts: Dict[str, int]
    image_sizes: Dict[str, Tuple[int, int]]  # min/max sizes
    seed: int

class PlantVillageDataset(torch.utils.data.Dataset):
    """
    PlantVillage color image dataset loader.
    
    Args:
        root_path: Path to /plantvillage dataset/color/
        split: 'train', 'val', or 'test'
        transform: Optional torchvision transform
        seed: Random seed for reproducibility
    
    Returns:
        (image: Tensor[3, 224, 224], label: int, class_name: str)
    """
    
    def __init__(
        self,
        root_path: Path,
        split: str = 'train',
        transform=None,
        seed: int = 42
    ):
        self.root_path = Path(root_path)
        self.split = split
        self.transform = transform
        self.seed = seed
        
        # Load metadata from plantvillage_metadata.json
        self.metadata: DatasetMetadata = self._load_metadata()
        
        # Load image paths and labels
        self.image_paths: List[Path] = []
        self.labels: List[int] = []
        self._populate_dataset()
    
    def __len__(self) -> int:
        """Return dataset size."""
        pass
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """Return (image, label, class_name)."""
        pass
    
    @staticmethod
    def load_and_validate(root_path: Path) -> DatasetMetadata:
        """
        Load PlantVillage dataset and validate:
        - All 37 class folders exist
        - No corrupted images
        - Total count = 47,394
        
        Returns: DatasetMetadata
        """
        pass

class PlantDocDataset(torch.utils.data.Dataset):
    """
    PlantDoc dataset loader with train/val/test splits.
    
    Args:
        root_path: Path to /platdoc dataset/
        split: 'train', 'val', or 'test'
        transform: Optional transform
        seed: Random seed
    
    Returns:
        (image: Tensor[3, 224, 224], label: int, crop_type: str)
    """
    
    def __init__(
        self,
        root_path: Path,
        split: str = 'train',
        transform=None,
        seed: int = 42
    ):
        pass
    
    @staticmethod
    def load_and_validate(root_path: Path) -> DatasetMetadata:
        """Load PlantDoc and validate structure."""
        pass

# Factory function
def get_dataset_loader(
    dataset_name: str,
    root_path: Path,
    split: str,
    transform=None,
    seed: int = 42
) -> torch.utils.data.Dataset:
    """
    Factory function to get dataset loader.
    
    Args:
        dataset_name: 'plantvillage' or 'plantdoc'
        root_path: Path to dataset root
        split: 'train', 'val', 'test'
        transform: Optional augmentation
        seed: Reproducibility seed
    
    Returns: Dataset instance
    """
    pass
```

---

#### **Module: `data_splitter.py`**

```python
@dataclass
class DataSplit:
    """Represents a train/val/test split."""
    train_indices: List[int]
    val_indices: List[int]
    test_indices: List[int]
    split_ratios: Dict[str, float]  # {'train': 0.6, 'val': 0.2, 'test': 0.2}
    seed: int

class StratifiedSplitter:
    """Stratified train/val/test split preserving class distribution."""
    
    @staticmethod
    def split(
        dataset: torch.utils.data.Dataset,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        seed: int = 42
    ) -> DataSplit:
        """
        Create stratified splits.
        
        Ensures:
        - Class distribution preserved in each split
        - No image overlap
        - Deterministic (reproducible with seed)
        
        Returns: DataSplit object
        """
        pass

class NonIIDSplitter:
    """Dirichlet-based non-IID client splits for federated learning."""
    
    @dataclass
    class ClientDistribution:
        """Per-client data distribution."""
        client_id: int
        image_indices: List[int]
        class_distribution: Dict[int, int]  # {class_id: count}
        num_images: int
    
    @staticmethod
    def split_dirichlet(
        dataset: torch.utils.data.Dataset,
        num_clients: int = 10,
        alpha: float = 0.1,
        seed: int = 42
    ) -> List[ClientDistribution]:
        """
        Create non-IID splits using Dirichlet(alpha).
        
        Process:
        1. For each client k:
           - Sample per-class probabilities from Dirichlet(alpha * [1,...,1])
           - Sample images using multinomial distribution
        2. Result: Clients with skewed class distributions
        
        Guarantees:
        - Reproducible with seed
        - No overlap between clients
        - Unequal client sizes (~100-350 images per client)
        
        Returns: List[ClientDistribution]
        """
        pass
    
    @staticmethod
    def split_iid(
        dataset: torch.utils.data.Dataset,
        num_clients: int = 10,
        seed: int = 42
    ) -> List[ClientDistribution]:
        """Create balanced (IID) splits as sanity check."""
        pass
```

---

#### **Module: `augmentation.py`**

```python
from torchvision import transforms

class AugmentationPipeline:
    """Configurable augmentation with train/test variants."""
    
    @staticmethod
    def get_train_transforms(
        input_size: Tuple[int, int] = (224, 224),
        config: Dict = None
    ) -> transforms.Compose:
        """
        Training augmentation pipeline.
        
        Includes:
        - Resize: (224, 224)
        - Random horizontal flip: p=0.5
        - Random color jitter: brightness=0.2, contrast=0.2, saturation=0.2
        - Random Gaussian blur: kernel σ ∈ [0.5, 1.5]
        - Random rotation: ±15°
        - ImageNet normalization
        
        Returns: transforms.Compose instance
        """
        pass
    
    @staticmethod
    def get_test_transforms(
        input_size: Tuple[int, int] = (224, 224)
    ) -> transforms.Compose:
        """
        Deterministic test augmentation.
        
        Includes:
        - Resize: (224, 224)
        - Center crop (optional)
        - ImageNet normalization
        
        Returns: transforms.Compose instance
        """
        pass
    
    @staticmethod
    def get_transforms_from_config(config: Dict, split: str):
        """Load augmentation config from YAML."""
        pass
```

---

### 3.2 Models Module (`models/`)

#### **Module: `model_factory.py`**

```python
from abc import ABC, abstractmethod

class BaseModel(ABC):
    """Abstract base for teacher/student models."""
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, 3, 224, 224) → (B, num_classes)."""
        pass
    
    @abstractmethod
    def get_config(self) -> Dict:
        """Return model configuration."""
        pass

class ModelFactory:
    """Factory for creating teacher/student models."""
    
    SUPPORTED_MODELS = {
        'teacher': ['vit_base', 'efficientnet_b3'],
        'student': ['mobilenetv3_small', 'mobilenetv3_large']
    }
    
    @staticmethod
    def create_model(
        model_name: str,
        model_type: str,  # 'teacher' or 'student'
        num_classes: int = 37,
        pretrained: bool = True,
        **kwargs
    ) -> torch.nn.Module:
        """
        Create model instance.
        
        Args:
            model_name: e.g., 'vit_base', 'mobilenetv3_small'
            model_type: 'teacher' or 'student'
            num_classes: Output classes (default 37 for PlantVillage)
            pretrained: Use ImageNet weights
        
        Returns: Model instance
        
        Example:
            teacher = ModelFactory.create_model('vit_base', 'teacher', pretrained=True)
            student = ModelFactory.create_model('mobilenetv3_small', 'student', pretrained=True)
        """
        pass
    
    @staticmethod
    def from_config(config: Dict) -> Tuple[torch.nn.Module, torch.nn.Module]:
        """
        Create teacher and student from config.yaml.
        
        Args:
            config: Dict with 'models' section
        
        Returns: (teacher, student)
        """
        pass

# Specific model implementations
class ViTBase(torch.nn.Module):
    """Vision Transformer Base model."""
    
    def __init__(self, num_classes: int = 37, pretrained: bool = True):
        super().__init__()
        # Load from timm or transformers
        # Replace classification head
        pass
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, 224, 224) → (B, 37)"""
        pass

class MobileNetV3Small(torch.nn.Module):
    """MobileNetV3-Small model."""
    
    def __init__(self, num_classes: int = 37, pretrained: bool = True):
        super().__init__()
        # Load from torchvision
        pass
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, 224, 224) → (B, 37)"""
        pass
```

---

#### **Module: `model_utils.py`**

```python
class ModelCheckpoint:
    """Checkpoint management."""
    
    @staticmethod
    def save(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        loss: float,
        accuracy: float,
        filepath: Path,
        metadata: Dict = None
    ) -> None:
        """
        Save model checkpoint.
        
        Saves:
        - Model state_dict
        - Optimizer state
        - Epoch, loss, accuracy
        - Metadata (config, git hash, etc.)
        
        Filename convention: checkpoint_epoch_{epoch}_acc_{accuracy:.4f}.pt
        """
        pass
    
    @staticmethod
    def load(
        filepath: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer = None,
        device: str = 'cpu'
    ) -> Dict:
        """
        Load checkpoint.
        
        Handles GPU → CPU mapping if needed.
        
        Returns: {epoch, loss, accuracy, metadata}
        """
        pass
    
    @staticmethod
    def load_for_inference(
        filepath: Path,
        model: torch.nn.Module,
        device: str = 'cpu'
    ) -> None:
        """Load model weights for inference (no optimizer)."""
        pass
```

---

### 3.3 Federated Learning Module (`core/`)

#### **Module: `federated_server.py`**

```python
from abc import ABC, abstractmethod

@dataclass
class AggregationResult:
    """Result of aggregation round."""
    global_model_weights: Dict[str, torch.Tensor]
    aggregation_loss: float
    num_clients: int
    aggregation_time: float

class FederatedServer(ABC):
    """Abstract federated server."""
    
    def __init__(
        self,
        global_model: torch.nn.Module,
        num_clients: int = 10,
        device: str = 'cuda'
    ):
        self.global_model = global_model
        self.num_clients = num_clients
        self.device = device
        self.round = 0
    
    @abstractmethod
    def aggregate(
        self,
        client_models: List[torch.nn.Module],
        client_data_sizes: List[int]
    ) -> AggregationResult:
        """
        Aggregate client model updates.
        
        Args:
            client_models: List of client model states
            client_data_sizes: Number of samples per client (for weighted avg)
        
        Returns: AggregationResult with aggregated model
        """
        pass
    
    def select_clients(self, round_num: int) -> List[int]:
        """Select clients for this round. (All in v1)"""
        return list(range(self.num_clients))

class FedAvgServer(FederatedServer):
    """FedAvg: Simple weighted averaging."""
    
    def aggregate(
        self,
        client_models: List[torch.nn.Module],
        client_data_sizes: List[int]
    ) -> AggregationResult:
        """
        FedAvg aggregation:
        w_{t+1} = (1/K) * Σ w_k^{(t)}
        
        Weighted by data size.
        """
        pass

class FedProxServer(FederatedServer):
    """FedProx: Proximal term for non-IID stability."""
    
    def __init__(
        self,
        global_model: torch.nn.Module,
        num_clients: int = 10,
        device: str = 'cuda',
        mu: float = 0.01  # Proximal coefficient
    ):
        super().__init__(global_model, num_clients, device)
        self.mu = mu
    
    def aggregate(
        self,
        client_models: List[torch.nn.Module],
        client_data_sizes: List[int]
    ) -> AggregationResult:
        """
        FedProx aggregation:
        w_{t+1} = w_t - η * (∇f(w) + μ(w - w_t))
        
        Proximal penalty stabilizes non-IID training.
        """
        pass
```

---

#### **Module: `federated_client.py`**

```python
@dataclass
class ClientTrainResult:
    """Result of local training on one client."""
    client_id: int
    local_loss: float
    local_accuracy: float
    num_epochs: int
    num_samples: int
    update_size_mb: float
    training_time: float

class FederatedClient:
    """Federated learning client."""
    
    def __init__(
        self,
        client_id: int,
        train_dataset: torch.utils.data.Dataset,
        test_dataset: torch.utils.data.Dataset,
        model_student: torch.nn.Module,
        model_teacher: torch.nn.Module,
        config: Dict,
        device: str = 'cuda'
    ):
        self.client_id = client_id
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.model_student = model_student
        self.model_teacher = model_teacher
        self.config = config
        self.device = device
        
        # Setup optimizer
        self.optimizer = torch.optim.SGD(
            self.model_student.parameters(),
            lr=config['learning_rate'],
            momentum=config['momentum']
        )
        
        # Setup loss with KD
        self.criterion = self._setup_loss()
    
    def local_train(
        self,
        global_model: torch.nn.Module,
        num_epochs: int = 5
    ) -> ClientTrainResult:
        """
        Perform E local training epochs.
        
        Process:
        1. Receive global model
        2. Set student model to global weights
        3. For each epoch:
           - Load local data in batches (size 32)
           - Forward: student + teacher
           - Compute loss: CE + KD
           - Backward: update student
        4. Return updated model
        
        Returns: ClientTrainResult
        """
        # Download global model
        self.model_student.load_state_dict(global_model.state_dict())
        
        # Training loop
        for epoch in range(num_epochs):
            pass
        
        return ClientTrainResult(...)
    
    def forward_with_kd(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through student and teacher.
        
        Process:
        1. Student forward: compute gradients (requires_grad=True)
        2. Teacher forward: no gradients (with torch.no_grad())
        3. Compute loss: CE + KD
        4. Return: (student_logits, teacher_logits)
        
        Args:
            batch_x: (B, 3, 224, 224)
            batch_y: (B,) class labels
        
        Returns: (student_logits, teacher_logits)
        """
        with torch.no_grad():
            teacher_logits = self.model_teacher(batch_x)
        
        student_logits = self.model_student(batch_x)
        
        return student_logits, teacher_logits
    
    def evaluate_local(self) -> Dict[str, float]:
        """Evaluate on local test set."""
        pass
    
    def get_model_update(self) -> Dict[str, torch.Tensor]:
        """Return model state_dict for upload to server."""
        return self.model_student.state_dict()
    
    def set_global_model(self, global_weights: Dict[str, torch.Tensor]) -> None:
        """Receive aggregated model from server."""
        self.model_student.load_state_dict(global_weights)
```

---

#### **Module: `federated_training.py`**

```python
@dataclass
class FederatedTrainConfig:
    """Configuration for federated training."""
    algorithm: str  # 'fedavg' or 'fedprox'
    num_rounds: int
    num_clients: int
    local_epochs: int
    batch_size: int
    learning_rate: float
    use_kd: bool
    seed: int

class FederatedTrainer:
    """Orchestrate multi-round federated learning."""
    
    def __init__(
        self,
        config: FederatedTrainConfig,
        server: FederatedServer,
        clients: List[FederatedClient],
        val_loader: torch.utils.data.DataLoader,
        results_dir: Path
    ):
        self.config = config
        self.server = server
        self.clients = clients
        self.val_loader = val_loader
        self.results_dir = results_dir
        
        # Create results directory
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def run(self) -> Dict[str, torch.Tensor]:
        """
        Main federated learning loop.
        
        Process (per round):
        1. Select clients (all 10 in v1)
        2. Each client: local_train(E epochs)
        3. Server: aggregate model updates
        4. Evaluate on target domain (every 5 rounds)
        5. Save checkpoint if improved
        6. Log metrics
        
        Returns: Best model state_dict
        """
        
        # Initialize tracking
        history = {
            'round': [],
            'global_loss': [],
            'global_acc': [],
            'target_acc': [],
            'best_target_acc': 0.0,
            'best_round': 0
        }
        
        for round_num in range(self.config.num_rounds):
            print(f"\n=== Round {round_num+1}/{self.config.num_rounds} ===")
            
            # 1. Select clients
            selected_clients = self.server.select_clients(round_num)
            
            # 2. Local training
            client_results = []
            for client_id in selected_clients:
                result = self.clients[client_id].local_train(
                    self.server.global_model,
                    num_epochs=self.config.local_epochs
                )
                client_results.append(result)
            
            # 3. Aggregate
            client_models = [self.clients[i].model_student for i in selected_clients]
            client_sizes = [self.clients[i].train_dataset.__len__() for i in selected_clients]
            agg_result = self.server.aggregate(client_models, client_sizes)
            
            # 4. Evaluate (every 5 rounds)
            if round_num % 5 == 0:
                target_acc = self.evaluate_target_domain()
                history['target_acc'].append(target_acc)
            
            # 5. Save checkpoint
            if history['target_acc'][-1] > history['best_target_acc']:
                history['best_target_acc'] = history['target_acc'][-1]
                history['best_round'] = round_num
                self.save_checkpoint('best')
            
            # 6. Log metrics
            self.log_round_metrics(round_num, agg_result, client_results, history)
        
        return self.server.global_model.state_dict()
    
    def evaluate_target_domain(self) -> float:
        """Evaluate current global model on PlantDoc validation set."""
        pass
    
    def log_round_metrics(
        self,
        round_num: int,
        agg_result: AggregationResult,
        client_results: List[ClientTrainResult],
        history: Dict
    ) -> None:
        """Log per-round metrics to CSV."""
        pass
    
    def save_checkpoint(self, name: str = 'best') -> None:
        """Save model checkpoint."""
        pass
```

---

### 3.4 Knowledge Distillation Module (`distillation/`)

#### **Module: `distillation_loss.py`**

```python
class KnowledgeDistillationLoss(torch.nn.Module):
    """Standard knowledge distillation loss."""
    
    def __init__(
        self,
        temperature: float = 4.0,
        alpha: float = 0.5,
        reduction: str = 'mean'
    ):
        """
        Args:
            temperature: Temperature for soft targets (T ∈ [2, 20])
            alpha: Weight for hard labels vs soft targets (α ∈ [0, 1])
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(
        self,
        student_logits: torch.Tensor,
        hard_targets: torch.Tensor,
        teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute KD loss.
        
        L = α * L_CE(y, student) + (1-α) * T² * L_KL(teacher_soft, student_soft)
        
        Args:
            student_logits: (B, C) from student model
            hard_targets: (B,) ground truth labels
            teacher_logits: (B, C) from teacher model
        
        Returns: Scalar loss
        """
        
        # Hard target loss
        ce_loss = torch.nn.functional.cross_entropy(
            student_logits, hard_targets, reduction=self.reduction
        )
        
        # Soft target loss with temperature
        student_soft = torch.nn.functional.softmax(
            student_logits / self.temperature, dim=1
        )
        teacher_soft = torch.nn.functional.softmax(
            teacher_logits / self.temperature, dim=1
        )
        
        kl_loss = torch.nn.functional.kl_div(
            torch.log(student_soft),
            teacher_soft,
            reduction=self.reduction
        )
        
        # Combined loss
        total_loss = self.alpha * ce_loss + (1 - self.alpha) * (self.temperature ** 2) * kl_loss
        
        return total_loss

class AdaptiveKDLoss(KnowledgeDistillationLoss):
    """Adaptive KD: down-weight uncertain teacher predictions."""
    
    def forward(
        self,
        student_logits: torch.Tensor,
        hard_targets: torch.Tensor,
        teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Adaptive KD with entropy-based weighting.
        
        λ(x) = 1 - H(softmax(teacher_logits)) / log(C)
        
        High entropy → low λ → low KD weight
        Low entropy → high λ → high KD weight
        """
        
        # Compute teacher entropy
        teacher_probs = torch.nn.functional.softmax(teacher_logits, dim=1)
        entropy = -torch.sum(teacher_probs * torch.log(teacher_probs + 1e-8), dim=1)
        
        # Normalize to [0, 1]
        max_entropy = torch.tensor(torch.log(torch.tensor(teacher_logits.shape[1])))
        lambda_weights = 1 - entropy / max_entropy  # (B,)
        
        # Weighted KD loss
        ce_loss = torch.nn.functional.cross_entropy(
            student_logits, hard_targets, reduction='none'
        ).mean()
        
        # Apply adaptive weights to KD
        student_soft = torch.nn.functional.softmax(
            student_logits / self.temperature, dim=1
        )
        teacher_soft = torch.nn.functional.softmax(
            teacher_logits / self.temperature, dim=1
        )
        
        kl_loss = torch.nn.functional.kl_div(
            torch.log(student_soft),
            teacher_soft,
            reduction='none'
        ).sum(dim=1)
        
        # Weight KL by lambda
        weighted_kl = (lambda_weights * kl_loss).mean()
        
        total_loss = self.alpha * ce_loss + (1 - self.alpha) * (self.temperature ** 2) * weighted_kl
        
        return total_loss
```

---

### 3.5 Configuration Management (`config/`)

#### **Module: `config_loader.py`**

```python
from dataclasses import dataclass
from typing import Any, Dict
import yaml
from pathlib import Path

@dataclass
class Config:
    """Master configuration dataclass."""
    environment: Dict[str, Any]
    data: Dict[str, Any]
    models: Dict[str, Any]
    federated_learning: Dict[str, Any]
    knowledge_distillation: Dict[str, Any]
    edge_deployment: Dict[str, Any]
    optimization: Dict[str, Any] = None
    
    @staticmethod
    def load(config_path: Path) -> 'Config':
        """
        Load config from YAML and validate.
        
        Args:
            config_path: Path to config.yaml
        
        Returns: Config instance
        
        Raises: ValueError if validation fails
        """
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Validate required sections
        required = ['environment', 'data', 'models', 'federated_learning', 
                    'knowledge_distillation', 'edge_deployment']
        for section in required:
            if section not in config_dict:
                raise ValueError(f"Missing required section: {section}")
        
        return Config(**config_dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging."""
        pass
    
    def save(self, output_path: Path) -> None:
        """Save config to YAML."""
        pass
```

---

## 4. Data Flow Diagrams

### 4.1 Federated Learning Training Flow

```
┌─────────────────────────────────────────────────────────────────┐
│  ROUND t                                                        │
└─────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────┐
│ SERVER: Send global model w_t to all clients  │
└────────────────────┬───────────────────────────┘
                     │
        ┌────────────┴────────────┐
        ↓                         ↓
┌───────────────────┐    ┌───────────────────┐
│   CLIENT 1        │    │   CLIENT K        │
│ (267 images)      │    │ (267 images)      │
└───────────────────┘    └───────────────────┘
        │                         │
        ├─ Load w_t               │
        ├─ For E=5 epochs:        │
        │  ├─ Load mini-batch     │
        │  ├─ Forward (S + T)     │
        │  ├─ Compute KD loss     │
        │  └─ SGD update          │
        │                         ├─ Same as client 1
        ├─ Return w_1^(t)         │
        │                         ├─ Return w_K^(t)
        │                         │
        └────────────┬────────────┘
                     │
        ┌────────────↓────────────┐
        │ SERVER: Aggregate       │
        │ FedAvg: w_{t+1} =       │
        │   (1/K) * Σ w_k^(t)     │
        │ FedProx: w_{t+1} =      │
        │   w_t - η(∇f + μ*Δw)    │
        └────────────┬────────────┘
                     │
        ┌────────────↓────────────┐
        │ Evaluate w_{t+1} on     │
        │ PlantDoc val (every 5r) │
        └────────────┬────────────┘
                     │
        ┌────────────↓────────────┐
        │ t += 1                  │
        │ If t < 100: goto ROUND t│
        └────────────────────────┘
```

---

### 4.2 Knowledge Distillation Forward Pass

```
INPUT BATCH: x ∈ R^{B×3×224×224}

        ↓
    ┌───┴───┐
    │       │
    ↓       ↓
[TEACHER] [STUDENT]
    │       │
    ↓       ↓
(z_t)   (z_s)
 |1000|   |1000|
    │       │
    └───┬───┘
        ↓
    PROJECT TO 37 CLASSES
    z_t ∈ R^{B×37}  (teacher head)
    z_s ∈ R^{B×37}  (student head)
        │
        ├─ HARD TARGETS: y ∈ {0,...,36}
        │  L_CE = CE(z_s, y)
        │
        ├─ SOFT TARGETS (with temp T=4):
        │  p_t = softmax(z_t / T)
        │  p_s = softmax(z_s / T)
        │  L_KL = KL(p_t || p_s)
        │
        └─ COMBINED LOSS:
           L = 0.5 * L_CE + 0.5 * T² * L_KL
           
        ↓
    BACKPROP: ∇_θ_s L
    
        ↓
    SGD UPDATE: θ_s ← θ_s - lr * ∇_θ_s L
```

---

## 5. Technology Stack & Dependencies

### 5.1 Core Dependencies

```yaml
# requirements.txt
PyTorch: ~= 2.0.0          # Main ML framework
torchvision: ~= 0.15.0     # Vision utilities (models, transforms)
TensorFlow: ~= 2.12.0      # For TFLite conversion & inference
numpy: ~= 1.24.0           # Numerical computing
Pillow: ~= 9.5.0           # Image I/O
PyYAML: ~= 6.0             # Config file parsing
pandas: ~= 1.5.0           # Data frames for metrics
matplotlib: ~= 3.7.0       # Plotting
seaborn: ~= 0.12.0         # Statistical plots
scikit-learn: ~= 1.2.0     # Metrics (macro-F1, confusion matrix)
tqdm: ~= 4.65.0            # Progress bars
timm: ~= 0.6.0             # Model zoo (ViT, EfficientNet)
wandb: ~= 0.14.0           # (Optional) Experiment tracking
```

### 5.2 Development Environment

**Local Development (CPU):**
- OS: Linux (Ryzen 5500U)
- Python: 3.10+
- GPU: None (uses CPU only for unit tests)

**Cloud Training (GPU):**
- Platform: Kaggle Notebooks or Google Colab
- GPU: Tesla T4 or P100 (Kaggle), V100 (Colab)
- CUDA: 11.8+ (auto-managed by cloud)
- Python: 3.10+

---

## 6. Error Handling & Logging Strategy

### 6.1 Error Handling Hierarchy

```
┌─────────────────────────────────────┐
│ Custom Exceptions (base)            │
│ ├─ FedEdgeCropError                 │
│ │  ├─ DataLoadError                 │
│ │  ├─ ModelError                    │
│ │  ├─ FederatedLearningError        │
│ │  ├─ QuantizationError             │
│ │  └─ EvaluationError               │
└─────────────────────────────────────┘

Examples:
- DataLoadError: "PlantVillage dataset not found at {path}"
- ModelError: "Unknown model: mobilenetv3_xlarge"
- FederatedLearningError: "Client 3 training failed: OOM"
- QuantizationError: "Calibration failed: insufficient data"
```

### 6.2 Logging Strategy

```python
# All modules use standard Python logging
import logging

logger = logging.getLogger(__name__)

# Setup in main script
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(results_dir / 'training.log'),
        logging.StreamHandler()
    ]
)

# Usage in code
logger.info(f"Starting federated round {round_num}")
logger.warning(f"Client {client_id} has {len(dataset)} samples (less than expected)")
logger.error(f"Model evaluation failed: {e}")
```

---

## 7. State Management & Checkpointing

### 7.1 State Objects

```python
@dataclass
class FederatedState:
    """Complete state of federated learning at round t."""
    round: int
    global_model_weights: Dict[str, torch.Tensor]
    client_model_weights: List[Dict[str, torch.Tensor]]
    aggregation_loss: float
    target_domain_accuracy: float
    timestamp: datetime
    git_commit: str  # For reproducibility
    
    def to_checkpoint(self, path: Path) -> None:
        """Save to disk."""
        torch.save({
            'round': self.round,
            'global_model': self.global_model_weights,
            'loss': self.aggregation_loss,
            'target_acc': self.target_domain_accuracy,
            'timestamp': str(self.timestamp),
            'git_commit': self.git_commit
        }, path)
    
    @staticmethod
    def from_checkpoint(path: Path) -> 'FederatedState':
        """Load from disk."""
        pass
```

---

## 8. Reproducibility & Version Control

### 8.1 Reproducibility Checklist

```python
def setup_reproducibility(seed: int = 42, config: Dict = None) -> Dict:
    """Setup reproducible environment."""
    
    # Set all random seeds
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Capture environment info
    metadata = {
        'seed': seed,
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'python_version': f"{sys.version_info.major}.{sys.version_info.minor}",
        'git_commit': get_git_commit(),
        'timestamp': datetime.now().isoformat(),
        'hostname': socket.gethostname(),
        'gpu_model': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }
    
    return metadata
```

---

## 9. Performance Optimization Considerations

### 9.1 Memory Optimization

| Strategy | Benefit | Tradeoff |
|----------|---------|----------|
| Gradient accumulation | Train on larger effective batch | More iterations |
| Mixed precision (FP16) | 2x memory savings | Slightly lower accuracy |
| Data loading parallelization | Faster I/O | 4+ CPU threads needed |
| Model quantization (INT8) | 4x model size reduction | ~1-2 pp accuracy drop |

### 9.2 GPU Utilization

```python
# Profile GPU memory usage
import torch.profiler as profiler

with profiler.profile(
    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
    record_shapes=True
) as prof:
    # Training loop
    pass

print(prof.key_averages().table(sort_by="cuda_time_total"))
```

---

## 10. Scalability Notes

### 10.1 Future Extensibility

| Aspect | v1 (Locked) | v2 Potential |
|--------|-------------|-------------|
| Num clients | 10 | 100+ (requires gradient compression) |
| Num classes | 37 | 100+ (federated domain adaptation) |
| Model sizes | 2.5M-86M | Mixed (heterogeneous clients) |
| Rounds | 100 | Early stopping adaptive |
| Compression | None | Top-K sparsity, quantization-aware training |

---

## 11. Module Dependency Graph

```
config/
  └─ config_loader.py

data/
  ├─ dataset_loaders.py
  ├─ data_splitter.py
  ├─ augmentation.py
  └─ non_iid_sampler.py
      ↓ (depends on)

models/
  ├─ teacher_vit.py
  ├─ student_mobilenet.py
  ├─ model_factory.py
  └─ model_utils.py

core/
  ├─ federated_server.py
  ├─ federated_client.py
  │   ├─ (depends on) models/
  │   ├─ (depends on) distillation/
  │   └─ (depends on) data/
  ├─ federated_training.py
  │   └─ (depends on) core/{server, client}
  └─ communication_tracker.py

distillation/
  ├─ distillation_loss.py
  ├─ adaptive_kd_loss.py
  └─ teacher_student_integration.py

optimization/
  ├─ quantizer.py
  ├─ pruning.py
  └─ (depends on) models/

evaluation/
  ├─ cross_domain_eval.py
  ├─ metrics.py
  ├─ statistical_analysis.py
  └─ (depends on) data/

deployment/
  ├─ export_tflite.py
  ├─ edge_benchmarking.py
  └─ (depends on) optimization/

experiments/
  ├─ experiment_manager.py
  └─ (depends on) core/ + distillation/ + evaluation/ + deployment/

utils/
  ├─ reproducibility.py
  ├─ results_manager.py
  ├─ logging_utils.py
  └─ visualization.py
```

---

## 12. Design Patterns Used

### 12.1 Factory Pattern
**Location:** `models/model_factory.py`  
**Purpose:** Create teacher/student models without hardcoding architecture names  
**Benefit:** Easy to swap ViT-Base ↔ EfficientNet-B3, MobileNetV3-Small ↔ MobileNetV3-Large

### 12.2 Strategy Pattern
**Location:** `core/{federated_server.py, aggregation_strategies.py}`  
**Purpose:** Swap FedAvg ↔ FedProx without code changes  
**Benefit:** Clear comparison of algorithms, easy to add new aggregation methods

### 12.3 Observer Pattern
**Location:** `core/communication_tracker.py`  
**Purpose:** Track communication metrics without tight coupling  
**Benefit:** Logging is separate from training logic

### 12.4 Template Method Pattern
**Location:** `core/federated_training.py`  
**Purpose:** Define skeleton of training loop, leave details to subclasses  
**Benefit:** Easy to extend with custom training loops

### 12.5 Singleton Pattern
**Location:** `config/config_loader.py`  
**Purpose:** Single global config instance  
**Benefit:** Consistent config across all modules

---

## 13. API Summary (Quick Reference)

| Module | Primary Classes | Key Methods |
|--------|-----------------|-------------|
| `data/` | `PlantVillageDataset`, `PlantDocDataset`, `StratifiedSplitter`, `NonIIDSplitter` | `__getitem__`, `split()`, `split_dirichlet()` |
| `models/` | `ModelFactory`, `ViTBase`, `MobileNetV3Small` | `create_model()`, `forward()` |
| `core/` | `FedAvgServer`, `FedProxServer`, `FederatedClient`, `FederatedTrainer` | `aggregate()`, `local_train()`, `run()` |
| `distillation/` | `KnowledgeDistillationLoss`, `AdaptiveKDLoss` | `forward()` |
| `optimization/` | `Quantizer`, `Pruner` | `quantize_to_int8()`, `prune_channels()` |
| `evaluation/` | `CrossDomainEvaluator`, `ConfusionMatrixBuilder` | `evaluate()`, `compute_per_class_metrics()` |
| `deployment/` | `TFLiteExporter`, `EdgeBenchmark` | `export()`, `benchmark()` |

---

## 14. Next Steps (Implementation Roadmap)

### Phase 1: Foundation (Days 1-10)
1. [ ] Create module directory structure
2. [ ] Implement `config/config_loader.py`
3. [ ] Implement `data/dataset_loaders.py` + `data_splitter.py`
4. [ ] Implement `models/model_factory.py`
5. [ ] Write unit tests for above

### Phase 2: Core FL (Days 11-20)
6. [ ] Implement `core/federated_server.py` (FedAvg + FedProx)
7. [ ] Implement `core/federated_client.py`
8. [ ] Implement `distillation/distillation_loss.py`
9. [ ] Implement `core/federated_training.py`
10. [ ] Write integration tests

### Phase 3: Evaluation & Optimization (Days 21-35)
11. [ ] Implement `evaluation/cross_domain_eval.py`
12. [ ] Implement `optimization/quantizer.py`
13. [ ] Implement `deployment/export_tflite.py`
14. [ ] Implement `experiments/experiment_manager.py`

### Phase 4: Polish (Days 36-50)
15. [ ] Add optional features (adaptive KD, pruning)
16. [ ] Comprehensive testing
17. [ ] Documentation & examples

---

## Appendix A: Quick-Start Code Template

```python
# scripts/train_federated.py
from pathlib import Path
from config.config_loader import Config
from data.dataset_loaders import get_dataset_loader
from models.model_factory import ModelFactory
from core.federated_server import FedAvgServer
from core.federated_client import FederatedClient
from core.federated_training import FederatedTrainer, FederatedTrainConfig
from utils.reproducibility import setup_reproducibility

def main():
    # 1. Setup reproducibility
    config_dict = setup_reproducibility(seed=42)
    
    # 2. Load config
    config = Config.load('config/config.yaml')
    
    # 3. Load datasets
    train_loader = get_dataset_loader('plantvillage', split='train', transform=...)
    val_loader = get_dataset_loader('plantdoc', split='val', transform=...)
    
    # 4. Create models
    teacher = ModelFactory.create_model('vit_base', 'teacher', pretrained=True)
    student = ModelFactory.create_model('mobilenetv3_small', 'student', pretrained=True)
    
    # 5. Setup federated learning
    server = FedAvgServer(student, num_clients=10, device='cuda')
    clients = [FederatedClient(i, ...) for i in range(10)]
    
    # 6. Run training
    train_config = FederatedTrainConfig(...)
    trainer = FederatedTrainer(train_config, server, clients, val_loader, 'results/')
    trainer.run()

if __name__ == '__main__':
    main()
```

---

**Document Status:** ✅ READY FOR IMPLEMENTATION  
**Next Step:** Step 4 - Implementation (coding begins)

