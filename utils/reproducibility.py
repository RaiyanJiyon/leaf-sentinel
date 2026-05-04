"""
utils/reproducibility.py
------------------------
Seed setting and environment metadata capture.
Call set_seeds(42) and log_environment_metadata() at the start of every
training script to ensure fully reproducible runs.
"""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def set_seeds(seed: int = 42) -> None:
    """
    Set all random seeds for reproducibility.

    Covers: Python random, NumPy, PyTorch CPU, PyTorch CUDA.
    Also disables non-deterministic cuDNN optimisations.

    Args:
        seed: Integer seed value (default 42, locked for v1).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Random seeds set to %d", seed)


def get_git_commit() -> str:
    """
    Return the current HEAD commit hash, or 'unknown' if git is unavailable
    or the directory is not a git repository.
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


def get_environment_metadata(seed: int, cfg: dict | None = None) -> dict[str, Any]:
    """
    Collect hardware, software, and experiment metadata for reproducibility.

    Args:
        seed: The seed used for this run.
        cfg:  Optional config dict (logged as a snapshot).

    Returns:
        Dict with all reproducibility-critical information.
    """
    gpu_model: str | None = None
    cuda_version: str | None = None

    if torch.cuda.is_available():
        gpu_model = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda

    metadata: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_commit(),
        "seed": seed,
        "hardware": {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu_model": gpu_model,
            "cuda_version": cuda_version,
            "cpu_count": os.cpu_count(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
        },
        "software": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }

    if cfg is not None:
        # Snapshot key hyperparams only (avoid storing huge nested dicts)
        fl = cfg.get("federated_learning", {})
        kd = cfg.get("knowledge_distillation", {})
        metadata["config_snapshot"] = {
            "algorithm": fl.get("algorithm"),
            "num_rounds": fl.get("num_rounds"),
            "local_epochs": fl.get("local_epochs"),
            "num_clients": fl.get("num_clients"),
            "iid_mode": fl.get("iid_mode"),
            "non_iid_alpha": fl.get("non_iid_alpha"),
            "kd_enabled": kd.get("enabled"),
            "kd_temperature": kd.get("temperature"),
            "kd_alpha": kd.get("alpha"),
        }

    return metadata


def save_metadata(metadata: dict[str, Any], output_path: Path) -> None:
    """
    Write metadata dict to a JSON file.

    Args:
        metadata:    Dict returned by get_environment_metadata().
        output_path: Destination .json file path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("Metadata saved to %s", output_path)
