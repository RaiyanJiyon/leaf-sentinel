"""
utils/helpers.py
----------------
General-purpose helper functions used across the project.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """
    Count the total number of trainable parameters in a model.

    Args:
        model: PyTorch model.

    Returns:
        Integer parameter count.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """
    Estimate model size in megabytes (FP32 in-memory).

    Formula: trainable_params * 4 bytes / (1024 ** 2)

    Args:
        model: PyTorch model.

    Returns:
        Approximate FP32 size in MB.
    """
    return count_parameters(model) * 4 / (1024 ** 2)


def model_file_size_mb(filepath: Path) -> float:
    """
    Return the actual file size of a saved model checkpoint in MB.

    Args:
        filepath: Path to the .pt / .tflite / .onnx file.

    Returns:
        File size in MB.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return filepath.stat().st_size / (1024 ** 2)


def format_duration(seconds: float) -> str:
    """
    Format a duration in seconds to a human-readable string.

    Examples:
        3723  → "1h 02m 03s"
        90    → "1m 30s"
        45    → "45s"

    Args:
        seconds: Duration in seconds.

    Returns:
        Human-readable string.
    """
    seconds = int(seconds)
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def get_git_commit() -> str:
    """
    Return the current HEAD commit hash, or 'unknown' on failure.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def get_device(cfg: dict) -> torch.device:
    """
    Resolve the PyTorch device from config.

    Falls back to CPU if CUDA is requested but unavailable.

    Args:
        cfg: Full config dict.

    Returns:
        torch.device instance.
    """
    requested = cfg["environment"].get("device", "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        import warnings
        warnings.warn(
            "CUDA requested in config but not available — falling back to CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.device("cpu")
    return torch.device(requested)
