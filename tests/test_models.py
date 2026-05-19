"""
tests/test_models.py
---------------------
Unit tests for models/ (Phase 2).

Tests:
  - load_student_mobilenet forward pass → shape (B, 36)
  - load_teacher_vit forward pass → shape (B, 36)
  - get_teacher_and_student returns two nn.Module instances
  - get_teacher returns correct type (pretrained=False)
  - get_student returns correct type (pretrained=False)
  - ModelCheckpoint.save + load preserves weights exactly
  - ModelCheckpoint.load_for_inference loads weights into model
  - count_parameters(student) is in expected range (~1.5M–2.6M)
  - model_size_mb(student) is in expected range (~6–10 MB)
  - ModelCheckpoint.load raises FileNotFoundError on missing file
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from models.model_factory import get_student, get_teacher, get_teacher_and_student
from models.model_utils import ModelCheckpoint
from models.student_mobilenet import load_student_mobilenet
from models.teacher_vit import load_teacher_vit
from utils.helpers import count_parameters, model_size_mb


_BATCH = 2
_NUM_CLASSES = 36
_DUMMY_INPUT = torch.randn(_BATCH, 3, 224, 224)


# ---------------------------------------------------------------------------
# Forward pass shape
# ---------------------------------------------------------------------------

class TestStudentForwardPass:
    def test_output_shape(self, student_model):
        student_model.eval()
        with torch.no_grad():
            out = student_model(_DUMMY_INPUT)
        assert out.shape == (_BATCH, _NUM_CLASSES)

    def test_output_is_tensor(self, student_model):
        student_model.eval()
        with torch.no_grad():
            out = student_model(_DUMMY_INPUT)
        assert isinstance(out, torch.Tensor)

    def test_output_no_nan(self, student_model):
        student_model.eval()
        with torch.no_grad():
            out = student_model(_DUMMY_INPUT)
        assert not torch.isnan(out).any()


class TestTeacherForwardPass:
    def test_output_shape(self, teacher_model):
        teacher_model.eval()
        with torch.no_grad():
            out = teacher_model(_DUMMY_INPUT)
        assert out.shape == (_BATCH, _NUM_CLASSES)

    def test_output_is_tensor(self, teacher_model):
        teacher_model.eval()
        with torch.no_grad():
            out = teacher_model(_DUMMY_INPUT)
        assert isinstance(out, torch.Tensor)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

class TestModelFactory:
    def test_get_teacher_returns_nn_module(self, cfg):
        model = get_teacher(cfg, device="cpu")
        assert isinstance(model, nn.Module)

    def test_get_student_returns_nn_module(self, cfg):
        model = get_student(cfg, device="cpu")
        assert isinstance(model, nn.Module)

    def test_get_teacher_and_student_returns_tuple(self, cfg):
        teacher, student = get_teacher_and_student(cfg, device="cpu")
        assert isinstance(teacher, nn.Module)
        assert isinstance(student, nn.Module)

    def test_get_teacher_raises_on_unknown_model(self, cfg):
        import copy
        from utils.exceptions import ModelError
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["models"]["teacher"]["name"] = "nonexistent_model"
        with pytest.raises(ModelError):
            get_teacher(bad_cfg, device="cpu")

    def test_get_student_raises_on_unknown_model(self, cfg):
        import copy
        from utils.exceptions import ModelError
        bad_cfg = copy.deepcopy(cfg)
        bad_cfg["models"]["student"]["name"] = "nonexistent_model"
        with pytest.raises(ModelError):
            get_student(bad_cfg, device="cpu")


# ---------------------------------------------------------------------------
# Model parameter count
# ---------------------------------------------------------------------------

class TestModelSizes:
    def test_student_param_count_in_expected_range(self, student_model):
        # MobileNetV3-Small ~1.5M–2.6M trainable params
        params = count_parameters(student_model)
        assert 1_000_000 <= params <= 3_000_000, (
            f"Student has {params:,} params — outside expected 1M–3M range"
        )

    def test_student_size_mb_positive(self, student_model):
        size = model_size_mb(student_model)
        assert size > 0

    def test_student_size_mb_reasonable(self, student_model):
        # FP32 size: ~1.5M–2.6M params * 4 bytes / 1e6 = ~6–10 MB
        size = model_size_mb(student_model)
        assert 4.0 <= size <= 15.0, (
            f"Student FP32 size {size:.1f} MB outside expected 4–15 MB range"
        )

    def test_teacher_larger_than_student(self, teacher_model, student_model):
        teacher_params = count_parameters(teacher_model)
        student_params = count_parameters(student_model)
        assert teacher_params > student_params


# ---------------------------------------------------------------------------
# ModelCheckpoint
# ---------------------------------------------------------------------------

class TestModelCheckpoint:
    def test_save_and_load_roundtrip(self, student_model, tmp_path):
        ckpt_path = tmp_path / "test_checkpoint.pt"
        opt = torch.optim.SGD(student_model.parameters(), lr=0.01)

        # Capture original weights
        original_weights = {k: v.clone() for k, v in student_model.state_dict().items()}

        # Save checkpoint
        ModelCheckpoint.save(
            student_model, opt,
            epoch=5, loss=0.42, accuracy=0.88,
            filepath=ckpt_path,
            metadata={"notes": "test"},
        )
        assert ckpt_path.exists()

        # Modify model weights in-place
        for param in student_model.parameters():
            param.data.fill_(0.0)

        # Load checkpoint back
        info = ModelCheckpoint.load(ckpt_path, student_model, optimizer=opt, device="cpu")

        # Verify metadata
        assert info["epoch"] == 5
        assert abs(info["loss"] - 0.42) < 1e-6
        assert abs(info["accuracy"] - 0.88) < 1e-6

        # Verify weights were restored
        for key, original in original_weights.items():
            restored = student_model.state_dict()[key]
            assert torch.allclose(original, restored), f"Weight mismatch for key: {key}"

    def test_load_creates_file(self, student_model, tmp_path):
        ckpt_path = tmp_path / "ckpt.pt"
        opt = torch.optim.SGD(student_model.parameters(), lr=0.01)
        ModelCheckpoint.save(student_model, opt, epoch=1, loss=1.0, accuracy=0.5, filepath=ckpt_path)
        assert ckpt_path.exists()
        assert ckpt_path.stat().st_size > 0

    def test_load_for_inference(self, student_model, tmp_path):
        ckpt_path = tmp_path / "inference_ckpt.pt"
        opt = torch.optim.SGD(student_model.parameters(), lr=0.01)
        ModelCheckpoint.save(student_model, opt, epoch=1, loss=1.0, accuracy=0.5, filepath=ckpt_path)

        # Create a fresh model and load inference weights
        fresh_model = load_student_mobilenet(num_classes=36, pretrained=False)
        ModelCheckpoint.load_for_inference(ckpt_path, fresh_model, device="cpu")

        # Check weights match
        for k in student_model.state_dict():
            assert torch.allclose(
                student_model.state_dict()[k].float(),
                fresh_model.state_dict()[k].float(),
            ), f"Inference load weight mismatch for key: {k}"

    def test_load_missing_file_raises(self, student_model, tmp_path):
        with pytest.raises(FileNotFoundError):
            ModelCheckpoint.load(tmp_path / "nonexistent.pt", student_model)

    def test_checkpoint_returns_metadata(self, student_model, tmp_path):
        ckpt_path = tmp_path / "meta_ckpt.pt"
        opt = torch.optim.SGD(student_model.parameters(), lr=0.01)
        ModelCheckpoint.save(
            student_model, opt,
            epoch=3, loss=0.7, accuracy=0.75,
            filepath=ckpt_path,
            metadata={"git_commit": "abc123"},
        )
        info = ModelCheckpoint.load(ckpt_path, student_model)
        assert info["metadata"]["git_commit"] == "abc123"
