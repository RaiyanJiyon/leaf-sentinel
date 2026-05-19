"""
tests/test_data_loader.py
--------------------------
Unit tests for data/dataset_loaders.py and data/data_splitter.py (Phase 1).

Tests:
  - PlantVillageDataset.scan_directory returns sorted (path, label_id, class_name) list
  - PlantVillageDataset.__len__ matches split_indices count
  - PlantVillageDataset.__getitem__ returns (Tensor[3,H,W], int, str)
  - PlantDocDataset scans train/test splits correctly
  - StratifiedSplitter: no overlap between train/val/test indices
  - StratifiedSplitter: split sizes sum to total items
  - StratifiedSplitter: all original indices covered
  - NonIIDSplitter: returns num_clients distributions
  - NonIIDSplitter: all indices covered (no leakage, no missing)
  - AugmentationPipeline: train transforms produce a Tensor of shape (3, 224, 224)
  - AugmentationPipeline: test transforms produce a Tensor of shape (3, 224, 224)
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from data.augmentation import AugmentationPipeline
from data.class_mapping import PLANTDOC_CLASSES, PLANTVILLAGE_CLASSES
from data.data_splitter import NonIIDSplitter, StratifiedSplitter
from data.dataset_loaders import PlantDocDataset, PlantVillageDataset


# ---------------------------------------------------------------------------
# PlantVillageDataset
# ---------------------------------------------------------------------------

class TestPlantVillageDatasetScan:
    def test_returns_list_of_tuples(self, pv_sample_root):
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        assert isinstance(items, list)
        assert len(items) > 0
        path, label_id, class_name = items[0]
        assert isinstance(path, Path)
        assert isinstance(label_id, int)
        assert isinstance(class_name, str)

    def test_label_ids_in_valid_range(self, pv_sample_root):
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        for _, label_id, _ in items:
            assert 0 <= label_id <= 35

    def test_class_names_are_known(self, pv_sample_root):
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        for _, _, class_name in items:
            assert class_name in PLANTVILLAGE_CLASSES

    def test_result_is_sorted(self, pv_sample_root):
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        paths = [str(item[0]) for item in items]
        assert paths == sorted(paths)

    def test_excluded_classes_not_present(self, pv_sample_root, tmp_path):
        # Add an excluded class directory — it should be silently ignored
        from data.class_mapping import EXCLUDED_CLASSES
        excluded = list(EXCLUDED_CLASSES)[0]
        excl_dir = pv_sample_root / excluded
        excl_dir.mkdir(exist_ok=True)
        img = Image.new("RGB", (32, 32))
        img.save(excl_dir / "img.jpg")

        items = PlantVillageDataset.scan_directory(pv_sample_root)
        class_names = {cn for _, _, cn in items}
        for excl in EXCLUDED_CLASSES:
            assert excl not in class_names


class TestPlantVillageDatasetInstance:
    def test_len_matches_split_indices(self, pv_sample_root, cfg):
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        indices = list(range(len(items)))
        ds = PlantVillageDataset(pv_sample_root, indices)
        assert len(ds) == len(indices)

    def test_len_subset(self, pv_sample_root):
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        subset = list(range(min(3, len(items))))
        ds = PlantVillageDataset(pv_sample_root, subset)
        assert len(ds) == len(subset)

    def test_getitem_returns_correct_types(self, pv_sample_root, cfg):
        from torchvision import transforms
        tf = AugmentationPipeline.get_test_transforms(cfg["data"])
        items = PlantVillageDataset.scan_directory(pv_sample_root)
        ds = PlantVillageDataset(pv_sample_root, list(range(len(items))), transform=tf)
        img_tensor, label_id, class_name = ds[0]
        assert isinstance(img_tensor, torch.Tensor)
        assert img_tensor.shape == (3, 224, 224)
        assert isinstance(label_id, int)
        assert isinstance(class_name, str)


# ---------------------------------------------------------------------------
# PlantDocDataset
# ---------------------------------------------------------------------------

class TestPlantDocDataset:
    def test_scan_train_split(self, pd_sample_root):
        items = PlantDocDataset.scan_directory(pd_sample_root, "train")
        assert len(items) > 0

    def test_scan_test_split(self, pd_sample_root):
        items = PlantDocDataset.scan_directory(pd_sample_root, "test")
        assert len(items) > 0

    def test_label_ids_are_valid(self, pd_sample_root):
        items = PlantDocDataset.scan_directory(pd_sample_root, "train")
        for _, label_id, _ in items:
            assert 0 <= label_id <= 35

    def test_class_names_are_plantdoc_classes(self, pd_sample_root):
        items = PlantDocDataset.scan_directory(pd_sample_root, "train")
        for _, _, class_name in items:
            assert class_name in PLANTDOC_CLASSES

    def test_invalid_split_raises_value_error(self, pd_sample_root):
        with pytest.raises(ValueError, match="Invalid split"):
            PlantDocDataset(pd_sample_root, split="invalid")

    def test_len_greater_than_zero(self, pd_sample_root):
        ds = PlantDocDataset(pd_sample_root, split="train")
        assert len(ds) > 0


# ---------------------------------------------------------------------------
# StratifiedSplitter
# ---------------------------------------------------------------------------

class TestStratifiedSplitter:
    def _make_inputs(self, n=90, num_classes=4):
        """Create n image paths and cycling labels for num_classes classes."""
        paths = [Path(f"/fake/img_{i}.jpg") for i in range(n)]
        labels = [i % num_classes for i in range(n)]
        return paths, labels

    def test_no_overlap_train_val(self):
        paths, labels = self._make_inputs(90, 4)
        split = StratifiedSplitter.split(paths, labels, seed=42)
        assert len(set(split.train_indices) & set(split.val_indices)) == 0

    def test_no_overlap_train_test(self):
        paths, labels = self._make_inputs(90, 4)
        split = StratifiedSplitter.split(paths, labels, seed=42)
        assert len(set(split.train_indices) & set(split.test_indices)) == 0

    def test_no_overlap_val_test(self):
        paths, labels = self._make_inputs(90, 4)
        split = StratifiedSplitter.split(paths, labels, seed=42)
        assert len(set(split.val_indices) & set(split.test_indices)) == 0

    def test_all_indices_covered(self):
        paths, labels = self._make_inputs(90, 4)
        split = StratifiedSplitter.split(paths, labels, seed=42)
        all_indices = set(split.train_indices) | set(split.val_indices) | set(split.test_indices)
        assert all_indices == set(range(len(paths)))

    def test_approximate_ratios(self):
        n = 120
        paths, labels = self._make_inputs(n, 4)
        split = StratifiedSplitter.split(paths, labels, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
        # Allow ±5% tolerance
        assert abs(len(split.train_indices) / n - 0.6) < 0.05
        assert abs(len(split.val_indices)  / n - 0.2) < 0.05
        assert abs(len(split.test_indices) / n - 0.2) < 0.05

    def test_reproducible_with_same_seed(self):
        paths, labels = self._make_inputs(60, 4)
        split_a = StratifiedSplitter.split(paths, labels, seed=42)
        split_b = StratifiedSplitter.split(paths, labels, seed=42)
        assert split_a.train_indices == split_b.train_indices


# ---------------------------------------------------------------------------
# NonIIDSplitter
# ---------------------------------------------------------------------------

class TestNonIIDSplitter:
    def _make_inputs(self, n=200, num_classes=10):
        paths = [Path(f"/fake/img_{i}.jpg") for i in range(n)]
        labels = [i % num_classes for i in range(n)]
        return paths, labels

    def test_returns_correct_num_clients(self):
        paths, labels = self._make_inputs(200, 10)
        dists = NonIIDSplitter.split_dirichlet(paths, labels, num_clients=10, alpha=0.5, seed=42)
        assert len(dists) == 10

    def test_all_indices_covered(self):
        n = 200
        paths, labels = self._make_inputs(n, 10)
        dists = NonIIDSplitter.split_dirichlet(paths, labels, num_clients=10, alpha=0.5, seed=42)
        all_indices = set()
        for dist in dists:
            all_indices.update(dist.image_indices)
        assert len(all_indices) == n

    def test_no_overlap_between_clients(self):
        paths, labels = self._make_inputs(200, 10)
        dists = NonIIDSplitter.split_dirichlet(paths, labels, num_clients=10, alpha=0.5, seed=42)
        seen: set[int] = set()
        for dist in dists:
            client_set = set(dist.image_indices)
            assert len(client_set & seen) == 0, "Clients have overlapping indices"
            seen |= client_set

    def test_iid_split_returns_correct_num_clients(self):
        paths, labels = self._make_inputs(200, 10)
        dists = NonIIDSplitter.split_iid(paths, labels, num_clients=10, seed=42)
        assert len(dists) == 10

    def test_iid_all_indices_covered(self):
        n = 200
        paths, labels = self._make_inputs(n, 10)
        dists = NonIIDSplitter.split_iid(paths, labels, num_clients=10, seed=42)
        all_indices = set()
        for dist in dists:
            all_indices.update(dist.image_indices)
        assert len(all_indices) == n

    def test_client_distribution_has_num_images_set(self):
        paths, labels = self._make_inputs(200, 10)
        dists = NonIIDSplitter.split_dirichlet(paths, labels, num_clients=5, alpha=0.5, seed=42)
        for dist in dists:
            assert dist.num_images == len(dist.image_indices)
            assert dist.num_images > 0


# ---------------------------------------------------------------------------
# AugmentationPipeline
# ---------------------------------------------------------------------------

class TestAugmentationPipeline:
    def test_train_transforms_output_shape(self, cfg):
        tf = AugmentationPipeline.get_train_transforms(cfg["data"])
        img = Image.new("RGB", (64, 64))
        tensor = tf(img)
        assert tensor.shape == (3, 224, 224)

    def test_test_transforms_output_shape(self, cfg):
        tf = AugmentationPipeline.get_test_transforms(cfg["data"])
        img = Image.new("RGB", (64, 64))
        tensor = tf(img)
        assert tensor.shape == (3, 224, 224)

    def test_from_config_train(self, cfg):
        tf = AugmentationPipeline.from_config(cfg["data"], split="train")
        img = Image.new("RGB", (128, 128))
        tensor = tf(img)
        assert tensor.shape == (3, 224, 224)

    def test_from_config_val(self, cfg):
        tf = AugmentationPipeline.from_config(cfg["data"], split="val")
        img = Image.new("RGB", (128, 128))
        tensor = tf(img)
        assert tensor.shape == (3, 224, 224)

    def test_train_transforms_returns_float_tensor(self, cfg):
        tf = AugmentationPipeline.get_train_transforms(cfg["data"])
        img = Image.new("RGB", (64, 64))
        tensor = tf(img)
        assert tensor.dtype == torch.float32
