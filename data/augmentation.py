"""
data/augmentation.py
--------------------
torchvision transform pipelines for training and evaluation.
All parameters come from config['data'] — no hardcoding.
"""

from __future__ import annotations

from torchvision import transforms


class AugmentationPipeline:
    """
    Factory for torchvision transform pipelines.
    All config values are read from the 'data' sub-dict of config.yaml.
    """

    @staticmethod
    def get_train_transforms(data_cfg: dict) -> transforms.Compose:
        """
        Heavy augmentation pipeline for training.

        Args:
            data_cfg: config['data'] dict.

        Returns:
            torchvision.transforms.Compose
        """
        aug = data_cfg["aug_train"]
        size: list[int] = data_cfg["input_size"]  # [H, W]
        mean: list[float] = data_cfg["imagenet_mean"]
        std: list[float] = data_cfg["imagenet_std"]

        return transforms.Compose([
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(p=aug["flip_p"]),
            transforms.ColorJitter(
                brightness=aug["jitter_brightness"],
                contrast=aug["jitter_contrast"],
                saturation=aug["jitter_saturation"],
            ),
            transforms.GaussianBlur(
                kernel_size=3,
                sigma=(aug["blur_sigma_min"], aug["blur_sigma_max"]),
            ),
            transforms.RandomRotation(degrees=aug["rotate_degrees"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    @staticmethod
    def get_test_transforms(data_cfg: dict) -> transforms.Compose:
        """
        Minimal pipeline for validation and test (resize only — no data aug).

        Args:
            data_cfg: config['data'] dict.

        Returns:
            torchvision.transforms.Compose
        """
        size: list[int] = data_cfg["input_size"]
        mean: list[float] = data_cfg["imagenet_mean"]
        std: list[float] = data_cfg["imagenet_std"]

        return transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    @staticmethod
    def from_config(data_cfg: dict, split: str) -> transforms.Compose:
        """
        Convenience wrapper: return the correct pipeline for a given split.

        Args:
            data_cfg: config['data'] dict.
            split:    'train' | 'val' | 'test'

        Returns:
            torchvision.transforms.Compose

        Raises:
            ValueError: If split is not one of the three valid values.
        """
        if split == "train":
            return AugmentationPipeline.get_train_transforms(data_cfg)
        if split in ("val", "test"):
            return AugmentationPipeline.get_test_transforms(data_cfg)
        raise ValueError(
            f"Unknown split '{split}'. Expected 'train', 'val', or 'test'."
        )
