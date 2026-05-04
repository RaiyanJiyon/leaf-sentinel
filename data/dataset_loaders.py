"""
data/dataset_loaders.py
-----------------------
PyTorch Dataset classes for PlantVillage and PlantDoc.

Usage:
    items = PlantVillageDataset.scan_directory(root)
    paths, labels = [i[0] for i in items], [i[1] for i in items]
    split = StratifiedSplitter.split(paths, labels)
    train_ds = PlantVillageDataset(root, split.train_indices, train_tf)
    loader = make_dataloader(train_ds, batch_size=32, shuffle=True, num_workers=4)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset

from data.class_mapping import (
    CLASS_TO_LABEL,
    EXCLUDED_CLASSES,
    NUM_CLASSES,
    PLANTDOC_TO_PLANTVILLAGE,
    PLANTVILLAGE_CLASSES,
    PLANTDOC_CLASSES,
)

logger = logging.getLogger(__name__)

# Supported image suffixes (case-insensitive check handled in scan)
_IMAGE_SUFFIXES: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


# ── Metadata dataclass ────────────────────────────────────────────────────────
@dataclass
class DatasetMetadata:
    name: str
    root_path: str
    num_classes: int
    num_images: int
    class_names: list[str]
    class_to_count: dict[str, int] = field(default_factory=dict)
    excluded_classes: list[str] = field(default_factory=list)
    seed: int = 42
    generated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "root_path": self.root_path,
            "num_classes": self.num_classes,
            "num_images": self.num_images,
            "class_names": self.class_names,
            "class_to_count": self.class_to_count,
            "excluded_classes": self.excluded_classes,
            "seed": self.seed,
            "generated_at": self.generated_at,
        }


# ── PlantVillageDataset ───────────────────────────────────────────────────────
class PlantVillageDataset(Dataset):
    """
    PyTorch Dataset for the PlantVillage colour subset.

    Args:
        root_path:     Root folder containing one sub-folder per class.
        split_indices: Indices into the full item list (from scan_directory)
                       that belong to this split.
        transform:     Optional torchvision transform pipeline.
        seed:          Seed used when building split_indices (stored for metadata).
    """

    def __init__(
        self,
        root_path: Path,
        split_indices: list[int],
        transform: Optional[Callable] = None,
        seed: int = 42,
    ) -> None:
        self.root_path = Path(root_path)
        self.transform = transform
        self.seed = seed
        all_items = PlantVillageDataset.scan_directory(self.root_path)
        self._items: list[tuple[Path, int, str]] = [all_items[i] for i in split_indices]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        """
        Returns:
            (image_tensor [3,224,224], label_id, class_name)
        """
        path, label_id, class_name = self._items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            logger.warning("Skipping corrupted image %s: %s", path, exc)
            # Return a black tensor so the batch remains intact
            img = Image.new("RGB", (224, 224), color=0)
        if self.transform is not None:
            img = self.transform(img)
        return img, label_id, class_name

    @staticmethod
    def scan_directory(root_path: Path) -> list[tuple[Path, int, str]]:
        """
        Walk root_path/<class>/*.jpg, filter excluded classes, return sorted items.

        Args:
            root_path: Dataset root with one sub-folder per class.

        Returns:
            Sorted list of (image_path, label_id, class_name).
        """
        root_path = Path(root_path)
        items: list[tuple[Path, int, str]] = []
        for class_dir in sorted(root_path.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            if class_name in EXCLUDED_CLASSES:
                continue
            if class_name not in CLASS_TO_LABEL:
                logger.warning(
                    "Unknown class folder '%s' in %s — skipping.", class_name, root_path
                )
                continue
            label_id = CLASS_TO_LABEL[class_name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in _IMAGE_SUFFIXES:
                    items.append((img_path, label_id, class_name))
        return items

    @staticmethod
    def validate(root_path: Path, seed: int = 42) -> DatasetMetadata:
        """
        Validate that all 36 expected class folders exist and count images.

        Args:
            root_path: Dataset root.
            seed:      Logged in metadata.

        Returns:
            DatasetMetadata with per-class counts.
        """
        root_path = Path(root_path)
        items = PlantVillageDataset.scan_directory(root_path)
        class_to_count: dict[str, int] = {}
        for _, _, class_name in items:
            class_to_count[class_name] = class_to_count.get(class_name, 0) + 1

        # Warn about missing expected classes
        for cls in PLANTVILLAGE_CLASSES:
            if cls not in class_to_count:
                logger.warning("Expected class '%s' not found in %s.", cls, root_path)

        metadata = DatasetMetadata(
            name="plantvillage",
            root_path=str(root_path),
            num_classes=len(class_to_count),
            num_images=len(items),
            class_names=list(class_to_count.keys()),
            class_to_count=class_to_count,
            excluded_classes=list(EXCLUDED_CLASSES),
            seed=seed,
            generated_at=datetime.now().isoformat(),
        )
        logger.info(
            "PlantVillage: %d classes, %d images validated.", metadata.num_classes, metadata.num_images
        )
        return metadata


# ── PlantDocDataset ───────────────────────────────────────────────────────────
class PlantDocDataset(Dataset):
    """
    PyTorch Dataset for the PlantDoc field dataset.

    Label IDs are mapped to the PlantVillage label space via
    PLANTDOC_TO_PLANTVILLAGE (defined in data/class_mapping.py).

    Args:
        root_path: Root folder (e.g. data/sample_subset/plantdoc).
                   Must contain 'train/' and optionally 'test/' sub-directories.
        split:     'train' | 'val' | 'test'
        transform: Optional torchvision transform pipeline.
        seed:      Used for reproducible val split from train set.
    """

    def __init__(
        self,
        root_path: Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        seed: int = 42,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
        self.root_path = Path(root_path)
        self.split = split
        self.transform = transform
        self.seed = seed
        self._items = PlantDocDataset.scan_directory(self.root_path, split)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        """
        Returns:
            (image_tensor [3,224,224], plantvillage_label_id, plantdoc_class_name)
        """
        path, label_id, class_name = self._items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            logger.warning("Skipping corrupted image %s: %s", path, exc)
            img = Image.new("RGB", (224, 224), color=0)
        if self.transform is not None:
            img = self.transform(img)
        return img, label_id, class_name

    @staticmethod
    def scan_directory(root_path: Path, split: str) -> list[tuple[Path, int, str]]:
        """
        Scan the split sub-folder, mapping class names to PlantVillage label IDs.

        The PlantDoc dataset structure is:
            root_path/
                train/<class>/*.jpg
                test/<class>/*.jpg

        'val' re-uses 'train' items — splitting is handled externally by
        PlantDocDataset.get_val_split().

        Args:
            root_path: Dataset root.
            split:     'train' | 'val' | 'test'

        Returns:
            Sorted list of (image_path, plantvillage_label_id, plantdoc_class_name).
        """
        root_path = Path(root_path)
        # 'val' uses the 'train' directory; external splitter selects indices
        folder = "test" if split == "test" else "train"
        split_dir = root_path / folder
        if not split_dir.exists():
            logger.warning("PlantDoc split dir not found: %s", split_dir)
            return []

        items: list[tuple[Path, int, str]] = []
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            if class_name not in PLANTDOC_TO_PLANTVILLAGE:
                logger.warning(
                    "Unknown PlantDoc class '%s' — skipping.", class_name
                )
                continue
            label_id = PLANTDOC_TO_PLANTVILLAGE[class_name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in _IMAGE_SUFFIXES:
                    items.append((img_path, label_id, class_name))
        return items

    @staticmethod
    def validate(root_path: Path, seed: int = 42) -> DatasetMetadata:
        """
        Validate PlantDoc dataset and return metadata.

        Args:
            root_path: Dataset root.
            seed:      Logged in metadata.

        Returns:
            DatasetMetadata for the 'train' split.
        """
        root_path = Path(root_path)
        items = PlantDocDataset.scan_directory(root_path, "train")
        class_to_count: dict[str, int] = {}
        for _, _, class_name in items:
            class_to_count[class_name] = class_to_count.get(class_name, 0) + 1

        for cls in PLANTDOC_CLASSES:
            if cls not in class_to_count:
                logger.warning("Expected PlantDoc class '%s' not found in %s.", cls, root_path)

        metadata = DatasetMetadata(
            name="plantdoc",
            root_path=str(root_path),
            num_classes=len(class_to_count),
            num_images=len(items),
            class_names=list(class_to_count.keys()),
            class_to_count=class_to_count,
            seed=seed,
            generated_at=datetime.now().isoformat(),
        )
        logger.info(
            "PlantDoc: %d classes, %d train images validated.", metadata.num_classes, metadata.num_images
        )
        return metadata


# ── Convenience factory ────────────────────────────────────────────────────────
def get_dataset_loader(
    dataset_name: str,
    root_path: Path,
    split: str,
    split_indices: Optional[list[int]] = None,
    transform: Optional[Callable] = None,
    seed: int = 42,
) -> Dataset:
    """
    Factory to build either PlantVillageDataset or PlantDocDataset.

    Args:
        dataset_name:  'plantvillage' | 'plantdoc'
        root_path:     Root path to the dataset.
        split:         'train' | 'val' | 'test'
        split_indices: Required for 'plantvillage' (from StratifiedSplitter).
        transform:     Optional transform pipeline.
        seed:          Reproducibility seed.

    Returns:
        A PyTorch Dataset instance.

    Raises:
        ValueError: If dataset_name is not recognised.
    """
    if dataset_name == "plantvillage":
        if split_indices is None:
            raise ValueError(
                "split_indices must be provided for 'plantvillage'. "
                "Run StratifiedSplitter.split() first."
            )
        return PlantVillageDataset(root_path, split_indices, transform, seed)
    if dataset_name == "plantdoc":
        return PlantDocDataset(root_path, split, transform, seed)
    raise ValueError(
        f"Unknown dataset '{dataset_name}'. "
        "Expected 'plantvillage' or 'plantdoc'."
    )
