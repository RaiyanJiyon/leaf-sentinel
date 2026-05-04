"""
data/data_utils.py
------------------
Small helpers used across the data module.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def compute_image_hash(path: Path) -> str:
    """
    Compute the MD5 hash of an image file (for duplicate detection).

    Args:
        path: Path to the image file.

    Returns:
        Hex-encoded MD5 string.
    """
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_overlap(set_a: list[int], set_b: list[int]) -> bool:
    """
    Return True if set_a and set_b share no elements.

    Args:
        set_a: First list of indices.
        set_b: Second list of indices.

    Returns:
        True if the intersection is empty, False otherwise.
    """
    return len(set(set_a) & set(set_b)) == 0


def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for weighted sampling or loss.

    Formula: w_c = N / (K * n_c)  where N=total, K=num_classes, n_c=count of class c.
    Classes with zero samples receive weight 0.

    Args:
        labels:      List of integer label IDs.
        num_classes: Total number of classes.

    Returns:
        Float32 Tensor of shape [num_classes].
    """
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for label in labels:
        counts[label] += 1
    total = len(labels)
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        if counts[c] > 0:
            weights[c] = total / (num_classes * counts[c])
    return weights


def _worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker independently for reproducibility."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed + worker_id)
    import numpy as np
    np.random.seed(worker_seed + worker_id)


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int = 42,
    pin_memory: bool = False,
) -> DataLoader:
    """
    Build a DataLoader with reproducible worker seeds.

    Args:
        dataset:     PyTorch Dataset.
        batch_size:  Number of samples per batch.
        shuffle:     Whether to shuffle the data.
        num_workers: Number of parallel workers (0 = main process only).
        seed:        Base seed for worker init.
        pin_memory:  Enable pinned memory (True on GPU, False on CPU).

    Returns:
        torch.utils.data.DataLoader
    """
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )
