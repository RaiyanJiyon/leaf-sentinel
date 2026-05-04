"""
config/config_loader.py
-----------------------
Load, validate, and resolve paths from config.yaml.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from utils.exceptions import ConfigError, DataLoadError


# ── Required top-level sections ──────────────────────────────────────────────
_REQUIRED_SECTIONS = [
    "environment",
    "data",
    "models",
    "federated_learning",
    "knowledge_distillation",
    "edge_deployment",
]


def load_config(config_path: str | Path) -> dict:
    """
    Load and validate config.yaml.

    Args:
        config_path: Path to config.yaml

    Returns:
        Validated config dict.

    Raises:
        ConfigError: If a required section is missing or the file is unreadable.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open("r") as f:
        try:
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse config YAML: {exc}") from exc

    if not isinstance(cfg, dict):
        raise ConfigError("Config file must be a YAML mapping (dict).")

    for section in _REQUIRED_SECTIONS:
        if section not in cfg:
            raise ConfigError(
                f"Missing required config section: '{section}'. "
                f"Expected sections: {_REQUIRED_SECTIONS}"
            )

    return cfg


def get_data_root(cfg: dict, dataset: str) -> Path:
    """
    Resolve the correct dataset root path based on the current environment.

    Args:
        cfg:     Full config dict (from load_config).
        dataset: One of 'plantvillage', 'plantdoc_train', 'plantdoc_test'.

    Returns:
        Resolved Path that exists on disk.

    Raises:
        DataLoadError: If no valid path is found for the current environment.
        ConfigError:   If dataset name is unrecognised.
    """
    is_cloud: bool = cfg["environment"].get("is_cloud", False)
    data_cfg: dict = cfg["data"]

    path_map: dict[str, list[str]] = {
        "plantvillage": [
            data_cfg.get("kaggle_plantvillage_path", "") if is_cloud else "",
            data_cfg.get("colab_plantvillage_path", "") if is_cloud else "",
            data_cfg.get("local_sample_plantvillage", ""),
        ],
        "plantdoc_train": [
            data_cfg.get("kaggle_plantdoc_train", "") if is_cloud else "",
            data_cfg.get("local_sample_plantdoc", ""),
        ],
        "plantdoc_test": [
            data_cfg.get("kaggle_plantdoc_test", "") if is_cloud else "",
            data_cfg.get("local_sample_plantdoc", ""),
        ],
    }

    if dataset not in path_map:
        raise ConfigError(
            f"Unknown dataset '{dataset}'. "
            f"Valid options: {list(path_map.keys())}"
        )

    for raw_path in path_map[dataset]:
        if not raw_path:
            continue
        path = Path(raw_path)
        if path.exists():
            return path

    raise DataLoadError(
        f"Could not locate dataset '{dataset}'. "
        f"Checked paths: {path_map[dataset]}. "
        f"is_cloud={is_cloud}. "
        "Set is_cloud=true in config or ensure sample_subset exists locally."
    )


def save_config(cfg: dict, output_path: Path) -> None:
    """
    Write config dict to YAML at output_path.

    Args:
        cfg:         Config dict.
        output_path: Destination .yaml file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
