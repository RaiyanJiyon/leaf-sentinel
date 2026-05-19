"""
tests/conftest.py
-----------------
Shared pytest fixtures used across all test modules.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

# Make the project root importable regardless of how pytest is invoked.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Tiny dummy dataset (returns 3-tuples like PlantVillageDataset)
# ---------------------------------------------------------------------------

class DummyDataset(Dataset):
    """Minimal in-memory dataset that mimics PlantVillageDataset's item format."""

    def __init__(self, n: int = 20, num_classes: int = 36) -> None:
        self.n = n
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple:
        # Returns (image_tensor, label_id, class_name) — same as real datasets
        return torch.randn(3, 224, 224), idx % self.num_classes, "dummy_class"


# ---------------------------------------------------------------------------
# Config fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def cfg():
    """Load the real project config.yaml once per test session."""
    from config.config_loader import load_config
    return load_config(_PROJECT_ROOT / "config" / "config.yaml")


# ---------------------------------------------------------------------------
# Model fixtures  (pretrained=False — no internet / fast)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def student_model():
    """Return a freshly initialised MobileNetV3-Small (no pretrained weights)."""
    from models.student_mobilenet import load_student_mobilenet
    return load_student_mobilenet(num_classes=36, pretrained=False, device="cpu")


@pytest.fixture(scope="session")
def teacher_model():
    """Return a freshly initialised ViT-Base (no pretrained weights, fast)."""
    from models.teacher_vit import load_teacher_vit
    return load_teacher_vit(num_classes=36, pretrained=False, device="cpu")


# ---------------------------------------------------------------------------
# Dummy dataset fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_dataset():
    """Small in-memory dataset, 20 samples, 36 classes."""
    return DummyDataset(n=20, num_classes=36)


@pytest.fixture
def dummy_dataset_small():
    """Extra-small in-memory dataset, 8 samples, 4 classes."""
    return DummyDataset(n=8, num_classes=4)


# ---------------------------------------------------------------------------
# Temporary PlantVillage-like directory fixture
# ---------------------------------------------------------------------------

def _make_pv_dir(root: Path, classes: list[str], images_per_class: int = 3) -> Path:
    """Create a minimal PlantVillage folder structure with tiny PNG images."""
    for cls in classes:
        cls_dir = root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(images_per_class):
            img = Image.new("RGB", (32, 32), color=(i * 30, i * 20, i * 10))
            img.save(cls_dir / f"img_{i:02d}.jpg")
    return root


@pytest.fixture
def pv_sample_root(tmp_path):
    """
    Temporary directory with 4 PlantVillage classes, 3 images each.
    Uses real class names so scan_directory picks them up.
    """
    from data.class_mapping import PLANTVILLAGE_CLASSES
    classes = PLANTVILLAGE_CLASSES[:4]
    return _make_pv_dir(tmp_path / "plantvillage", classes, images_per_class=3)


@pytest.fixture
def pd_sample_root(tmp_path):
    """
    Temporary directory with a PlantDoc train/test structure.
    Uses 3 PlantDoc class names, 2 images each.
    """
    from data.class_mapping import PLANTDOC_CLASSES
    classes = PLANTDOC_CLASSES[:3]
    root = tmp_path / "plantdoc"
    for split in ("train", "test"):
        _make_pv_dir(root / split, classes, images_per_class=2)
    return root
