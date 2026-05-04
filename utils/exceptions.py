"""
utils/exceptions.py
-------------------
Custom exception hierarchy for Fed-EdgeCrop.
Import all exceptions from here — never raise raw built-ins for project errors.
"""


class FedEdgeCropError(Exception):
    """Base exception for all Fed-EdgeCrop errors."""


class ConfigError(FedEdgeCropError):
    """Raised when config.yaml is missing, malformed, or has invalid values."""


class DataLoadError(FedEdgeCropError):
    """Raised when a dataset cannot be found or loaded (bad path, corrupt file, etc.)."""


class ModelError(FedEdgeCropError):
    """Raised when a model cannot be created, loaded, or has an invalid architecture."""


class FederatedLearningError(FedEdgeCropError):
    """Raised when federated training fails (e.g. client OOM, aggregation error)."""


class QuantizationError(FedEdgeCropError):
    """Raised when model quantization or TFLite export fails."""


class EvaluationError(FedEdgeCropError):
    """Raised when evaluation cannot be completed (e.g. empty loader, metric error)."""
