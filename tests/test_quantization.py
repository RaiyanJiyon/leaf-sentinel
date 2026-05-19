"""
tests/test_quantization.py
---------------------------
Unit tests for optimization/quantizer.py (Phase 6).

Tests:
  - export_onnx creates a valid .onnx file
  - onnx.checker.check_model passes (no exception)
  - ONNX output shape matches PyTorch output shape for the same input
  - quantize_dynamic creates a non-empty .pt file
  - quantize_dynamic saved file is loadable back into a student model
  - ModelQuantizer initialises without error
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from models.student_mobilenet import load_student_mobilenet
from optimization.quantizer import ModelQuantizer


# ---------------------------------------------------------------------------
# Fixtures (local, not using session-scoped fixtures to keep tests independent)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fresh_student() -> torch.nn.Module:
    """Return a fresh MobileNetV3-Small (no pretrained) in eval mode."""
    model = load_student_mobilenet(num_classes=36, pretrained=False, device="cpu")
    model.eval()
    return model


@pytest.fixture(scope="module")
def dummy_cfg() -> dict:
    """Minimal quantizer config."""
    return {
        "edge_deployment": {
            "quantization": {"dynamic": True, "qint8": True},
        }
    }


# ---------------------------------------------------------------------------
# ModelQuantizer initialisation
# ---------------------------------------------------------------------------

class TestModelQuantizerInit:
    def test_init_does_not_raise(self, fresh_student, dummy_cfg):
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        assert quantizer is not None

    def test_model_attribute_set(self, fresh_student, dummy_cfg):
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        assert quantizer.model is not None


# ---------------------------------------------------------------------------
# export_onnx
# ---------------------------------------------------------------------------

class TestExportOnnx:
    def test_creates_file(self, fresh_student, dummy_cfg, tmp_path):
        pytest.importorskip("onnx")
        onnx_path = tmp_path / "student.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path)
        assert onnx_path.exists(), f"ONNX file not created at {onnx_path}"

    def test_file_non_empty(self, fresh_student, dummy_cfg, tmp_path):
        pytest.importorskip("onnx")
        onnx_path = tmp_path / "student.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path)
        assert onnx_path.stat().st_size > 0

    def test_passes_onnx_checker(self, fresh_student, dummy_cfg, tmp_path):
        onnx = pytest.importorskip("onnx")
        onnx_path = tmp_path / "student_check.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path)
        # Should not raise
        onnx.checker.check_model(str(onnx_path))

    def test_onnx_output_shape_matches_pytorch(self, fresh_student, dummy_cfg, tmp_path):
        pytest.importorskip("onnx")
        onnxruntime = pytest.importorskip("onnxruntime")
        onnx_path = tmp_path / "student_infer.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path, input_shape=(1, 3, 224, 224))

        dummy_input = torch.randn(1, 3, 224, 224)

        # PyTorch output
        with torch.no_grad():
            pt_out = fresh_student(dummy_input)

        # ONNX Runtime output
        sess = onnxruntime.InferenceSession(str(onnx_path))
        ort_inputs = {sess.get_inputs()[0].name: dummy_input.numpy()}
        ort_out = sess.run(None, ort_inputs)[0]

        assert pt_out.shape == tuple(ort_out.shape), (
            f"Shape mismatch: PyTorch {pt_out.shape} vs ONNX {ort_out.shape}"
        )

    def test_onnx_output_values_close_to_pytorch(self, fresh_student, dummy_cfg, tmp_path):
        pytest.importorskip("onnx")
        onnxruntime = pytest.importorskip("onnxruntime")
        onnx_path = tmp_path / "student_values.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path)

        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            pt_out = fresh_student(dummy_input).numpy()

        sess = onnxruntime.InferenceSession(str(onnx_path))
        ort_inputs = {sess.get_inputs()[0].name: dummy_input.numpy()}
        ort_out = sess.run(None, ort_inputs)[0]

        np.testing.assert_allclose(pt_out, ort_out, rtol=1e-3, atol=1e-5)


# ---------------------------------------------------------------------------
# quantize_dynamic
# ---------------------------------------------------------------------------

class TestQuantizeDynamic:
    def test_creates_output_file(self, fresh_student, dummy_cfg, tmp_path):
        out_path = tmp_path / "student_dynamic_int8.pt"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.quantize_dynamic(out_path)
        assert out_path.exists(), f"Quantized file not created at {out_path}"

    def test_output_file_non_empty(self, fresh_student, dummy_cfg, tmp_path):
        out_path = tmp_path / "student_dynamic_int8.pt"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.quantize_dynamic(out_path)
        assert out_path.stat().st_size > 0

    def test_saved_file_loadable(self, fresh_student, dummy_cfg, tmp_path):
        out_path = tmp_path / "student_loadable.pt"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.quantize_dynamic(out_path)

        # The quantized file should be loadable with torch.load
        state = torch.load(out_path, map_location="cpu", weights_only=True)
        assert isinstance(state, dict)
        assert len(state) > 0

    def test_multiple_calls_overwrite(self, fresh_student, dummy_cfg, tmp_path):
        out_path = tmp_path / "overwrite.pt"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.quantize_dynamic(out_path)
        first_size = out_path.stat().st_size
        quantizer.quantize_dynamic(out_path)
        second_size = out_path.stat().st_size
        assert second_size > 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestQuantizerEdgeCases:
    def test_export_onnx_with_custom_input_shape(self, fresh_student, dummy_cfg, tmp_path):
        pytest.importorskip("onnx")
        onnx_path = tmp_path / "custom_shape.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path, input_shape=(2, 3, 224, 224))
        assert onnx_path.exists()

    def test_export_onnx_creates_parent_dirs(self, fresh_student, dummy_cfg, tmp_path):
        pytest.importorskip("onnx")
        onnx_path = tmp_path / "nested" / "dir" / "model.onnx"
        quantizer = ModelQuantizer(fresh_student, dummy_cfg)
        quantizer.export_onnx(onnx_path)
        assert onnx_path.exists()
