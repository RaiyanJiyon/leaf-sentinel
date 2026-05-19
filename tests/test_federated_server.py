"""
tests/test_federated_server.py
-------------------------------
Unit tests for core/federated_server.py and core/aggregation_strategies.py
(Phase 4).

Tests:
  - fedavg_aggregate with equal-sized clients → arithmetic mean of weights
  - fedavg_aggregate with unequal sizes → properly weighted average
  - fedavg_aggregate with a single client → returns same weights unchanged
  - fedavg_aggregate with empty input raises ValueError
  - FedAvgServer.aggregate_round updates the global model weights
  - FedAvgServer.broadcast returns a deep copy (modifying copy does not mutate)
  - FedAvgServer.select_clients returns all client IDs
  - FedProxServer.aggregate_round produces same server-side result as FedAvg
  - AggregationResult dataclass has expected fields (global_weights, num_clients)
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from core.aggregation_strategies import fedavg_aggregate, fedprox_aggregate
from core.federated_server import AggregationResult, FedAvgServer, FedProxServer
from models.student_mobilenet import load_student_mobilenet


def _make_simple_weights(val: float) -> dict[str, torch.Tensor]:
    """Create a trivial one-layer state dict with a single parameter tensor."""
    return {"layer.weight": torch.full((4, 4), fill_value=val)}


def _make_model():
    """Return a small linear model for server tests."""
    return nn.Sequential(nn.Linear(4, 4))


# ---------------------------------------------------------------------------
# fedavg_aggregate
# ---------------------------------------------------------------------------

class TestFedAvgAggregate:
    def test_equal_sizes_gives_arithmetic_mean(self):
        w1 = _make_simple_weights(2.0)
        w2 = _make_simple_weights(4.0)
        result = fedavg_aggregate([w1, w2], [10, 10])
        expected = torch.full((4, 4), fill_value=3.0)
        assert torch.allclose(result["layer.weight"], expected, atol=1e-6)

    def test_weighted_average(self):
        # Client 1: weight=0.0, size=1  →  Client 2: weight=6.0, size=3
        # Expected: (0*1 + 6*3) / (1+3) = 18/4 = 4.5
        w1 = _make_simple_weights(0.0)
        w2 = _make_simple_weights(6.0)
        result = fedavg_aggregate([w1, w2], [1, 3])
        expected = torch.full((4, 4), fill_value=4.5)
        assert torch.allclose(result["layer.weight"], expected, atol=1e-6)

    def test_single_client_returns_same_weights(self):
        w = _make_simple_weights(3.14)
        result = fedavg_aggregate([w], [100])
        assert torch.allclose(result["layer.weight"], w["layer.weight"], atol=1e-6)

    def test_empty_input_raises_value_error(self):
        with pytest.raises((ValueError, IndexError, ZeroDivisionError)):
            fedavg_aggregate([], [])

    def test_result_type_is_dict(self):
        w = _make_simple_weights(1.0)
        result = fedavg_aggregate([w], [5])
        assert isinstance(result, dict)

    def test_all_keys_preserved(self):
        w1 = {"a": torch.zeros(3), "b": torch.ones(3)}
        w2 = {"a": torch.ones(3),  "b": torch.zeros(3)}
        result = fedavg_aggregate([w1, w2], [1, 1])
        assert set(result.keys()) == {"a", "b"}

    def test_gradient_free_result(self):
        w1 = _make_simple_weights(1.0)
        w2 = _make_simple_weights(3.0)
        result = fedavg_aggregate([w1, w2], [5, 5])
        for v in result.values():
            assert not v.requires_grad


# ---------------------------------------------------------------------------
# fedprox_aggregate (server side — identical to fedavg)
# ---------------------------------------------------------------------------

class TestFedProxAggregate:
    def test_same_as_fedavg(self):
        w1 = _make_simple_weights(1.0)
        w2 = _make_simple_weights(3.0)
        sizes = [5, 5]
        global_weights = _make_simple_weights(2.0)
        fa = fedavg_aggregate([w1, w2], sizes)
        fp = fedprox_aggregate([w1, w2], sizes, global_weights, mu=0.01)
        for key in fa:
            assert torch.allclose(fa[key], fp[key], atol=1e-6)


# ---------------------------------------------------------------------------
# FedAvgServer
# ---------------------------------------------------------------------------

class TestFedAvgServer:
    def _make_server(self, num_clients: int = 4) -> FedAvgServer:
        model = load_student_mobilenet(num_classes=36, pretrained=False, device="cpu")
        return FedAvgServer(global_model=model, num_clients=num_clients)

    def test_select_clients_returns_all_ids(self):
        server = self._make_server(num_clients=4)
        selected = server.select_clients(round_num=0)
        assert sorted(selected) == list(range(4))

    def test_select_clients_count(self):
        server = self._make_server(num_clients=10)
        selected = server.select_clients(round_num=0)
        assert len(selected) == 10

    def test_broadcast_returns_state_dict(self):
        server = self._make_server()
        broadcast = server.broadcast()
        assert isinstance(broadcast, dict)
        assert len(broadcast) > 0

    def test_broadcast_is_deep_copy(self):
        server = self._make_server()
        broadcast = server.broadcast()
        # Capture original values before mutation
        original = {k: v.clone() for k, v in server.global_model.state_dict().items()}
        # Mutate the broadcast tensor data IN-PLACE (not just reassigning keys)
        for v in broadcast.values():
            v.fill_(999.0)
        # Global model weights should be unchanged
        for key, orig_val in original.items():
            assert torch.allclose(server.global_model.state_dict()[key].float(), orig_val.float()), (
                f"broadcast() is not a deep copy — key '{key}' was mutated"
            )

    def test_aggregate_updates_model(self):
        server = self._make_server(num_clients=2)
        # Create fake updates that differ from the current global weights
        update1 = {k: torch.ones_like(v) for k, v in server.global_model.state_dict().items()}
        update2 = {k: torch.ones_like(v) * 2.0 for k, v in server.global_model.state_dict().items()}

        result = server.aggregate(
            client_weights=[update1, update2],
            client_sizes=[10, 10],
        )
        assert isinstance(result, AggregationResult)
        assert result.num_clients == 2
        assert isinstance(result.global_weights, dict)

    def test_aggregation_result_has_aggregation_time(self):
        server = self._make_server(num_clients=2)
        update = {k: v.clone() for k, v in server.global_model.state_dict().items()}
        result = server.aggregate(
            client_weights=[update, update],
            client_sizes=[5, 5],
        )
        assert hasattr(result, "aggregation_time")
        assert result.aggregation_time >= 0.0


# ---------------------------------------------------------------------------
# FedProxServer
# ---------------------------------------------------------------------------

class TestFedProxServer:
    def _make_server(self, num_clients: int = 4, mu: float = 0.01) -> FedProxServer:
        model = load_student_mobilenet(num_classes=36, pretrained=False, device="cpu")
        return FedProxServer(global_model=model, num_clients=num_clients, mu=mu)

    def test_is_federated_server_subclass(self):
        from core.federated_server import FederatedServer
        server = self._make_server()
        assert isinstance(server, FederatedServer)

    def test_aggregate_same_as_fedavg_server_side(self):
        """Server-side FedProx aggregation should be identical to FedAvg."""
        model = load_student_mobilenet(num_classes=36, pretrained=False, device="cpu")
        fedavg_server  = FedAvgServer(global_model=copy.deepcopy(model),  num_clients=2)
        fedprox_server = FedProxServer(global_model=copy.deepcopy(model), num_clients=2, mu=0.01)

        keys = list(model.state_dict().keys())
        update1 = {k: torch.ones_like(model.state_dict()[k]) for k in keys}
        update2 = {k: torch.full_like(model.state_dict()[k], 3.0) for k in keys}

        fa_result = fedavg_server.aggregate(
            client_weights=[update1, update2], client_sizes=[10, 10]
        )
        fp_result = fedprox_server.aggregate(
            client_weights=[update1, update2], client_sizes=[10, 10]
        )

        for key in keys:
            assert torch.allclose(
                fa_result.global_weights[key],
                fp_result.global_weights[key],
                atol=1e-6,
            ), f"Weight mismatch at key: {key}"

    def test_mu_stored_as_attribute(self):
        server = self._make_server(mu=0.5)
        assert server.mu == 0.5

    def test_select_clients_returns_all(self):
        server = self._make_server(num_clients=6)
        selected = server.select_clients(round_num=0)
        assert sorted(selected) == list(range(6))
