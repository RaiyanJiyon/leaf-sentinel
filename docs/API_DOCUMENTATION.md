# Fed-EdgeCrop: API & Module Reference Documentation

> **Document Version:** 1.0 (August 2026)  
> **Status:** PRODUCTION SPECIFICATION  
> **Related Documents:** [DESIGN.md](DESIGN.md) | [FEATURE.md](FEATURE.md) | [DEPLOYMENT.md](DEPLOYMENT.md)

---

## Table of Contents

1. [Configuration (`config/`)](#1-configuration-config)
2. [Data Pipeline (`data/`)](#2-data-pipeline-data)
3. [Models (`models/`)](#3-models-models)
4. [Federated Learning Core (`core/`)](#4-federated-learning-core-core)
5. [Knowledge Distillation (`distillation/`)](#5-knowledge-distillation-distillation)
6. [Edge Optimization (`optimization/`)](#6-edge-optimization-optimization)
7. [Evaluation (`evaluation/`)](#7-evaluation-evaluation)
8. [Deployment (`deployment/`)](#8-deployment-deployment)
9. [Experiments (`experiments/`)](#9-experiments-experiments)

---

## 1. Configuration (`config/`)

### `config_loader.py`

#### `load_config(config_path: Union[str, Path]) -> Dict[str, Any]`
Loads and validates master configuration files written in YAML.

* **Parameters:**
  * `config_path`: File path to YAML configuration.
* **Returns:**
  * Dictionary containing parsed and validated parameters.
* **Raises:**
  * `FileNotFoundError`: If config file path is invalid.
  * `ValueError`: If required keys (`dataset`, `model`, `fl`, `kd`, `optimization`) are missing.

---

## 2. Data Pipeline (`data/`)

### `dataset_loaders.py`

#### `PlantVillageLoader(root_dir: str, split: str = 'train', transform: Optional[Callable] = None)`
PyTorch dataset loader for PlantVillage dataset (36 crop-disease classes).

* **Methods:**
  * `__len__() -> int`: Returns total count of image samples.
  * `__getitem__(idx: int) -> Tuple[torch.Tensor, int]`: Returns normalized tensor and class ID.
  * `get_class_names() -> List[str]`: Returns list of 36 target class names.

#### `PlantDocLoader(root_dir: str, transform: Optional[Callable] = None)`
PyTorch dataset loader for field-captured PlantDoc evaluation dataset.

---

### `non_iid_sampler.py`

#### `DirichletNonIIDSampler(dataset: Dataset, num_clients: int, alpha: float, seed: int = 42)`
Partitions dataset across clients according to a Dirichlet distribution $Dir(\alpha)$.

* **Parameters:**
  * `dataset`: Input dataset object.
  * `num_clients`: Number of federated clients (default: 10).
  * `alpha`: Concentration parameter controls heterogeneity ($\alpha \to 0$ for high non-IID, $\alpha \to \infty$ for IID).
* **Returns:**
  * `List[List[int]]`: List of sample indices for each client.

---

## 3. Models (`models/`)

### `teacher_vit.py`

#### `ViTTeacher(pretrained: bool = True, num_classes: int = 36)`
Vision Transformer (ViT-Base/16) teacher architecture.

* **Input shape:** `(B, 3, 224, 224)`
* **Output shape:** `(B, 36)` logits
* **Parameters count:** ~86.5M

---

### `student_mobilenet.py`

#### `MobileNetStudent(num_classes: int = 36, width_mult: float = 1.0)`
Lightweight MobileNetV3-Small student model for edge inference.

* **Input shape:** `(B, 3, 224, 224)`
* **Output shape:** `(B, 36)` logits
* **Parameters count:** ~1.52M (FP32) / 1.76 MB (INT8 Quantized TFLite)

---

### `model_factory.py`

#### `create_model(model_name: str, num_classes: int = 36, **kwargs) -> nn.Module`
Factory interface for model instantiation.

---

## 4. Federated Learning Core (`core/`)

### `federated_server.py`

#### `FederatedServer(model: nn.Module, strategy: str = 'fedavg')`
Orchestrates global model aggregation.

* **Methods:**
  * `aggregate(client_updates: List[Dict[str, Tensor]], client_weights: List[float]) -> Dict[str, Tensor]`:
    Executes parameter aggregation (FedAvg or FedProx).

---

### `federated_client.py`

#### `FederatedClient(client_id: int, dataset: Dataset, model: nn.Module)`
Simulates edge client training.

* **Methods:**
  * `train_epoch(global_weights: Dict[str, Tensor], epochs: int, lr: float) -> Tuple[Dict[str, Tensor], float]`:
    Executes local gradient updates and returns updated weights and local loss.

---

## 5. Knowledge Distillation (`distillation/`)

### `distillation_loss.py`

#### `KnowledgeDistillationLoss(alpha: float = 0.5, temperature: float = 4.0)`
Computes composite knowledge distillation loss:
$$\mathcal{L}_{KD} = \alpha \cdot \mathcal{L}_{CE}(y, \hat{y}_s) + (1 - \alpha) \cdot T^2 \cdot \mathcal{L}_{KL}\left(\sigma\left(\frac{z_s}{T}\right), \sigma\left(\frac{z_t}{T}\right)\right)$$

* **Parameters:**
  * `alpha`: Balance factor for hard cross-entropy loss ($\alpha=0.3$ default in FL trials; $1-\alpha$ weights the KL term).
  * `temperature`: Softmax smoothing temperature $T$ ($T=4.0$ default).

---

## 6. Edge Optimization (`optimization/`)

### `quantizer.py`

#### `quantize_model_int8(model_path: str, calibration_loader: DataLoader, output_path: str) -> str`
Converts PyTorch model checkpoint to INT8 TFLite model using Post-Training Quantization.

---

## 7. Evaluation (`evaluation/`)

### `cross_domain_eval.py`

#### `evaluate_domain_gap(model: nn.Module, source_loader: DataLoader, target_loader: DataLoader) -> Dict[str, float]`
Calculates Macro F1-score, accuracy, per-class precision/recall, and domain generalization performance gap between PlantVillage (lab) and PlantDoc (field).

---

## 8. Deployment (`deployment/`)

### `export_tflite.py`

#### `export_to_tflite(pytorch_model: nn.Module, export_path: str) -> None`
Executes end-to-end PyTorch -> ONNX -> TensorFlow -> TFLite conversion.

---

## 9. Experiments (`experiments/`)

### `run_experiments.py`

#### CLI Entrypoint
```bash
python -m experiments.run_experiments --config experiments/configs/multiseed_5runs.yaml
```
Automates multi-seed trial execution, logging metrics, summary CSV generation, and confidence interval calculation.
