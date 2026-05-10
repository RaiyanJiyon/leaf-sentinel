"""
optimization/quantizer.py
--------------------------
Post-training quantization and ONNX export for the student model.

Pipeline:
    FP32 PyTorch model
        ↓ quantize_dynamic()   → INT8 PyTorch model  (local CPU)
        ↓ export_onnx()        → .onnx file          (local CPU)

The TFLite conversion step (ONNX → TF → TFLite) lives in
deployment/export_tflite.py and requires TensorFlow + onnx2tf.

Usage:
    from optimization.quantizer import ModelQuantizer
    qz = ModelQuantizer(student_model, cfg)
    int8_model = qz.quantize_dynamic(output_path)
    onnx_path  = qz.export_onnx(output_path)
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Layers that benefit from dynamic INT8 quantization on CPU.
_QUANTIZABLE_LAYERS = {nn.Linear, nn.Conv2d}


class ModelQuantizer:
    """Wraps a student model with quantization and ONNX export utilities."""

    def __init__(self, model: nn.Module, config: dict) -> None:
        """
        Args:
            model:  Student model (FP32, already trained).
            config: Full config dict.
        """
        self.model = model
        self.config = config
        self._edge_cfg = config.get("edge_deployment", {})

    # ------------------------------------------------------------------
    # Dynamic INT8 quantization
    # ------------------------------------------------------------------

    def quantize_dynamic(self, output_path: Path) -> Path:
        """Apply PyTorch dynamic INT8 quantization and save.

        Dynamic quantization converts weights to INT8 and quantizes
        activations on the fly. No calibration data required.

        Args:
            output_path: Path to save the quantized .pt file.

        Returns:
            Path to the saved quantized model.

        Raises:
            RuntimeError: If quantization fails.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Applying dynamic INT8 quantization...")
        model_cpu = copy.deepcopy(self.model).cpu().eval()

        quantized = torch.quantization.quantize_dynamic(
            model_cpu,
            qconfig_spec=_QUANTIZABLE_LAYERS,
            dtype=torch.qint8,
        )

        torch.save(quantized.state_dict(), output_path)

        fp32_mb = _count_param_mb(self.model)
        int8_size = output_path.stat().st_size / 1e6
        logger.info(
            "Dynamic INT8 quantization done | FP32≈%.2fMB | INT8 file=%.2fMB | saved → %s",
            fp32_mb, int8_size, output_path,
        )
        return output_path

    def get_quantized_model(self) -> nn.Module:
        """Return a quantized model instance (in memory, not saved).

        Useful for accuracy comparison before saving.

        Returns:
            Quantized nn.Module (CPU only).
        """
        model_cpu = copy.deepcopy(self.model).cpu().eval()
        return torch.quantization.quantize_dynamic(
            model_cpu,
            qconfig_spec=_QUANTIZABLE_LAYERS,
            dtype=torch.qint8,
        )

    # ------------------------------------------------------------------
    # ONNX export
    # ------------------------------------------------------------------

    def export_onnx(
        self,
        output_path: Path,
        input_shape: tuple = (1, 3, 224, 224),
        opset_version: int = 17,
    ) -> Path:
        """Export the student model to ONNX format.

        Uses the legacy TorchScript-based exporter (``dynamo=False``) so
        that all weights are embedded directly in the ``.onnx`` file.
        This is required for compatibility with ``onnx2tf`` and for
        producing a single portable file.

        Args:
            output_path:   Destination .onnx file path.
            input_shape:   NCHW shape of the dummy input tensor.
            opset_version: ONNX opset version (17 recommended; PyTorch 2.11
                           dynamo exporter requires ≥18 but the legacy
                           exporter works with 12–17).

        Returns:
            Path to the exported .onnx file.

        Raises:
            ImportError:   If `onnx` is not installed.
            RuntimeError:  If ONNX checker detects an invalid graph.
        """
        try:
            import onnx
            import onnx.checker
        except ImportError as exc:
            raise ImportError(
                "onnx is required for ONNX export. "
                "Install it with: pip install onnx"
            ) from exc

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        model_cpu = copy.deepcopy(self.model).cpu().eval()
        dummy_input = torch.zeros(*input_shape)

        logger.info("Exporting model to ONNX → %s  (opset %d)", output_path, opset_version)
        # dynamo=False forces the legacy TorchScript-based exporter, which
        # embeds all weights in the file (no separate .data sidecar files).
        torch.onnx.export(
            model_cpu,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input":  {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            dynamo=False,
        )

        # Verify the exported graph is valid.
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

        size_mb = output_path.stat().st_size / 1e6
        logger.info("ONNX export verified OK | size=%.2f MB → %s", size_mb, output_path)
        return output_path

    # ------------------------------------------------------------------
    # Calibration dataset
    # ------------------------------------------------------------------

    def get_calibration_dataset(
        self,
        data_root: Path,
        num_samples: int = 500,
        seed: int = 42,
    ):
        """Build a DataLoader for INT8 PTQ calibration.

        Randomly samples images from PlantVillage for representative
        activation statistics (used by TFLite INT8 converter).

        Args:
            data_root:   PlantVillage dataset root directory.
            num_samples: Number of calibration images.
            seed:        Reproducibility seed.

        Returns:
            torch.utils.data.DataLoader with test transforms.
        """
        import random
        from data.augmentation import AugmentationPipeline
        from data.dataset_loaders import PlantVillageDataset
        from data.data_utils import make_dataloader

        data_root = Path(data_root)
        all_items = PlantVillageDataset.scan_directory(data_root)

        rng = random.Random(seed)
        chosen = rng.sample(range(len(all_items)), min(num_samples, len(all_items)))

        test_tf = AugmentationPipeline.get_test_transforms(self.config["data"])
        dataset = PlantVillageDataset(data_root, split_indices=chosen, transform=test_tf)

        return make_dataloader(
            dataset,
            batch_size=1,          # one image at a time for calibration
            shuffle=False,
            num_workers=0,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_param_mb(model: nn.Module) -> float:
    """Estimate FP32 in-memory size (params × 4 bytes)."""
    return sum(p.numel() for p in model.parameters()) * 4 / 1e6
