"""
models/model_utils.py
---------------------
Checkpointing and serialization utilities.

Usage:
    # Save
    ModelCheckpoint.save(student, opt, epoch=10, loss=0.5, accuracy=0.92, filepath=path)

    # Load for continued training
    info = ModelCheckpoint.load(path, student, optimizer=opt, device='cpu')
    print(info['epoch'])  # → 10

    # Load for inference only
    ModelCheckpoint.load_for_inference(path, student, device='cpu')
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ModelCheckpoint:
    """Static methods for saving and loading model checkpoints."""

    @staticmethod
    def save(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        loss: float,
        accuracy: float,
        filepath: Path,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Save a full training checkpoint.

        Saved keys: state_dict, optimizer_state, epoch, loss, accuracy, metadata.

        Args:
            model:      Model whose weights to save.
            optimizer:  Optimizer whose state to save.
            epoch:      Current epoch / FL round number.
            loss:       Last recorded loss value.
            accuracy:   Last recorded accuracy value.
            filepath:   Destination .pt file.
            metadata:   Optional extra dict (e.g. config snapshot, git commit).
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch,
                "loss": loss,
                "accuracy": accuracy,
                "metadata": metadata or {},
            },
            filepath,
        )
        logger.info("Saved checkpoint to %s", filepath)

    @staticmethod
    def load(
        filepath: Path,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """
        Load a training checkpoint into model (and optionally optimizer).

        Args:
            filepath:   Path to the .pt checkpoint file.
            model:      Model instance to load weights into.
            optimizer:  Optional optimizer to restore state into.
            device:     Device to map tensors to.

        Returns:
            Dict with keys: epoch, loss, accuracy, metadata.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        ckpt = torch.load(filepath, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if optimizer is not None and "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])

        logger.info(
            "Loaded checkpoint from %s (epoch=%s, acc=%.4f)",
            filepath,
            ckpt.get("epoch"),
            ckpt.get("accuracy", 0.0),
        )
        return {
            "epoch": ckpt.get("epoch"),
            "loss": ckpt.get("loss"),
            "accuracy": ckpt.get("accuracy"),
            "metadata": ckpt.get("metadata", {}),
        }

    @staticmethod
    def load_for_inference(
        filepath: Path,
        model: nn.Module,
        device: str = "cpu",
    ) -> None:
        """
        Load model weights only — no optimizer state.
        Sets the model to eval mode after loading.

        Args:
            filepath: Path to the .pt checkpoint file.
            model:    Model instance to load weights into.
            device:   Device to map tensors to.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        ckpt = torch.load(filepath, map_location=device, weights_only=False)
        # Federated training saves raw state_dict directly; centralized training
        # wraps it in a dict under "state_dict".
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
        model.load_state_dict(state_dict)
        model.eval()
        logger.info("Model loaded for inference from %s", filepath)


def get_model_size_mb(filepath: Path) -> float:
    """
    Return the on-disk size of a saved model file in megabytes.

    Args:
        filepath: Path to the model file (.pt, .tflite, .onnx, etc.).

    Returns:
        File size in MB.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return os.path.getsize(filepath) / 1_000_000
