"""
tests/test_config.py
--------------------
Unit tests for config/config_loader.py (Phase 0).

Tests:
  - load_config returns dict with all 6 required top-level keys
  - load_config raises ConfigError when a required section is missing
  - load_config raises ConfigError when the file does not exist
  - get_data_root raises ConfigError on an unrecognised dataset name
  - get_data_root raises DataLoadError when no valid path exists
  - save_config writes YAML that can be re-loaded cleanly
"""

import copy
from pathlib import Path

import pytest
import yaml

from config.config_loader import get_data_root, load_config, save_config
from utils.exceptions import ConfigError, DataLoadError

_REQUIRED_KEYS = [
    "environment",
    "data",
    "models",
    "federated_learning",
    "knowledge_distillation",
    "edge_deployment",
]


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_returns_dict_with_all_required_keys(self, cfg):
        for key in _REQUIRED_KEYS:
            assert key in cfg, f"Missing required key: '{key}'"

    def test_returns_dict(self, cfg):
        assert isinstance(cfg, dict)

    def test_file_not_found_raises_config_error(self, tmp_path):
        with pytest.raises(ConfigError):
            load_config(tmp_path / "nonexistent.yaml")

    def test_missing_required_section_raises_config_error(self, tmp_path, cfg):
        # Remove one required section and write to a temp file
        incomplete = copy.deepcopy(cfg)
        del incomplete["models"]
        bad_yaml = tmp_path / "bad_config.yaml"
        bad_yaml.write_text(yaml.dump(incomplete))
        with pytest.raises(ConfigError, match="models"):
            load_config(bad_yaml)

    def test_invalid_yaml_raises_config_error(self, tmp_path):
        bad_yaml = tmp_path / "invalid.yaml"
        bad_yaml.write_text("key: [unclosed bracket\n")
        with pytest.raises(ConfigError):
            load_config(bad_yaml)

    def test_non_mapping_yaml_raises_config_error(self, tmp_path):
        bad_yaml = tmp_path / "list.yaml"
        bad_yaml.write_text("- item1\n- item2\n")
        with pytest.raises(ConfigError):
            load_config(bad_yaml)

    def test_num_classes_is_36(self, cfg):
        assert cfg["data"]["num_classes"] == 36
        assert cfg["models"]["teacher"]["num_classes"] == 36
        assert cfg["models"]["student"]["num_classes"] == 36


# ---------------------------------------------------------------------------
# get_data_root
# ---------------------------------------------------------------------------

class TestGetDataRoot:
    def test_unknown_dataset_raises_config_error(self, cfg):
        with pytest.raises(ConfigError, match="Unknown dataset"):
            get_data_root(cfg, "nonexistent_dataset")

    def test_missing_path_raises_data_load_error(self, cfg, tmp_path):
        # Override both local paths to non-existent locations
        patched = copy.deepcopy(cfg)
        patched["environment"]["is_cloud"] = False
        patched["data"]["local_sample_plantvillage"] = str(tmp_path / "no_such_dir")
        patched["data"]["local_sample_plantdoc"] = str(tmp_path / "no_such_dir2")
        with pytest.raises(DataLoadError):
            get_data_root(patched, "plantvillage")

    def test_valid_local_sample_path_returned(self, cfg, tmp_path):
        # Point local_sample_plantvillage at an existing tmp dir
        patched = copy.deepcopy(cfg)
        patched["environment"]["is_cloud"] = False
        existing = tmp_path / "pv"
        existing.mkdir()
        patched["data"]["local_sample_plantvillage"] = str(existing)
        result = get_data_root(patched, "plantvillage")
        assert result == existing

    def test_returns_path_object(self, cfg, tmp_path):
        patched = copy.deepcopy(cfg)
        patched["environment"]["is_cloud"] = False
        existing = tmp_path / "pv"
        existing.mkdir()
        patched["data"]["local_sample_plantvillage"] = str(existing)
        result = get_data_root(patched, "plantvillage")
        assert isinstance(result, Path)


# ---------------------------------------------------------------------------
# save_config
# ---------------------------------------------------------------------------

class TestSaveConfig:
    def test_roundtrip(self, cfg, tmp_path):
        out = tmp_path / "saved_config.yaml"
        save_config(cfg, out)
        assert out.exists()
        reloaded = load_config(out)
        # All required keys must survive the roundtrip
        for key in _REQUIRED_KEYS:
            assert key in reloaded

    def test_creates_parent_directories(self, cfg, tmp_path):
        out = tmp_path / "nested" / "deep" / "config.yaml"
        save_config(cfg, out)
        assert out.exists()
