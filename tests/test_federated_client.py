"""
tests/test_federated_client.py
--------------------------------
Unit tests for core/federated_client.py (Phase 4).

Tests:
  - local_train returns a ClientTrainResult instance
  - ClientTrainResult has all expected fields with correct types
  - model_weights differ from global_weights after local training (learning occurs)
  - evaluate_local returns a dict with 'accuracy' and 'loss' keys
  - FedProx mode produces a valid ClientTrainResult
  - KD disabled (CE-only) mode runs without error
  - Update size is positive (serialised bytes > 0)
  - Training time is positive
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from core.federated_client import ClientTrainResult, FederatedClient
from models.student_mobilenet import load_student_mobilenet
from models.teacher_vit import load_teacher_vit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_client(
    cfg: dict,
    student_model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    dummy_dataset: Any,
    override_cfg: dict | None = None,
) -> FederatedClient:
    """Instantiate a FederatedClient with small datasets for fast testing."""
    import copy as _copy
    from torch.utils.data import Subset

    # Use a tiny subset — 8 samples (< batch_size=32 → single small batch)
    subset_train = Subset(dummy_dataset, list(range(8)))
    n_eval = min(4, len(dummy_dataset))
    subset_eval  = Subset(dummy_dataset, list(range(n_eval)))

    effective_cfg = _copy.deepcopy(cfg)
    if override_cfg:
        for section, values in override_cfg.items():
            effective_cfg[section].update(values)

    return FederatedClient(
        client_id=0,
        train_dataset=subset_train,
        eval_dataset=subset_eval,
        student_model=copy.deepcopy(student_model),  # fresh copy per client
        teacher_model=copy.deepcopy(teacher_model),
        config=effective_cfg,
        device="cpu",
    )


# ---------------------------------------------------------------------------
# local_train return type and fields
# ---------------------------------------------------------------------------

class TestLocalTrainReturnType:
    def test_returns_client_train_result(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        global_weights = copy.deepcopy(student_model.state_dict())
        result = client.local_train(global_weights, num_epochs=1, use_fedprox=False)
        assert isinstance(result, ClientTrainResult)

    def test_has_client_id_field(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert result.client_id == 0

    def test_has_local_loss_field(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert isinstance(result.local_loss, float)
        assert result.local_loss >= 0.0

    def test_has_local_accuracy_field(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert isinstance(result.local_accuracy, float)
        assert 0.0 <= result.local_accuracy <= 1.0

    def test_has_num_samples_field(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert result.num_samples > 0

    def test_has_model_weights_dict(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert isinstance(result.model_weights, dict)
        assert len(result.model_weights) > 0

    def test_has_update_size_mb_positive(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert result.update_size_mb > 0.0

    def test_has_training_time_positive(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert result.training_time >= 0.0


# ---------------------------------------------------------------------------
# Weights change after local training
# ---------------------------------------------------------------------------

class TestWeightsChangeAfterTrain:
    def test_weights_differ_from_global(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        global_weights = copy.deepcopy(student_model.state_dict())
        result = client.local_train(copy.deepcopy(global_weights), num_epochs=2)

        changed = False
        for key in global_weights:
            if not torch.equal(global_weights[key], result.model_weights[key]):
                changed = True
                break
        assert changed, "Weights did not change after local training"

    def test_num_epochs_stored_correctly(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=2)
        assert result.num_epochs == 2


# ---------------------------------------------------------------------------
# evaluate_local
# ---------------------------------------------------------------------------

class TestEvaluateLocal:
    def test_returns_dict(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        metrics = client.evaluate_local()
        assert isinstance(metrics, dict)

    def test_has_accuracy_key(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        metrics = client.evaluate_local()
        assert "accuracy" in metrics

    def test_has_loss_key(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        metrics = client.evaluate_local()
        assert "loss" in metrics

    def test_accuracy_in_valid_range(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        metrics = client.evaluate_local()
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_loss_is_positive(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        metrics = client.evaluate_local()
        assert metrics["loss"] >= 0.0


# ---------------------------------------------------------------------------
# FedProx mode
# ---------------------------------------------------------------------------

class TestFedProxMode:
    def test_fedprox_produces_valid_result(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1, use_fedprox=True)
        assert isinstance(result, ClientTrainResult)
        assert torch.isfinite(torch.tensor(result.local_loss))

    def test_fedprox_result_has_all_fields(self, cfg, student_model, teacher_model, dummy_dataset):
        client = _make_client(cfg, student_model, teacher_model, dummy_dataset)
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1, use_fedprox=True)
        assert result.num_samples > 0
        assert isinstance(result.model_weights, dict)


# ---------------------------------------------------------------------------
# CE-only mode (KD disabled)
# ---------------------------------------------------------------------------

class TestCEOnlyMode:
    def test_kd_disabled_runs_without_error(self, cfg, student_model, teacher_model, dummy_dataset):
        """With kd_enabled=False the client should use plain CE loss."""
        client = _make_client(
            cfg, student_model, teacher_model, dummy_dataset,
            override_cfg={"knowledge_distillation": {"enabled": False}},
        )
        result = client.local_train(copy.deepcopy(student_model.state_dict()), num_epochs=1)
        assert isinstance(result, ClientTrainResult)
        assert torch.isfinite(torch.tensor(result.local_loss))
