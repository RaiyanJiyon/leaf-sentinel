"""
Federated Learning server classes: FedAvg and FedProx.

Both servers use weighted averaging for aggregation (FedAvg formula).
FedProx differs only in that clients apply a proximal penalty locally.
"""

import copy
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch.nn as nn
from torch import Tensor

from core.aggregation_strategies import fedavg_aggregate, fedprox_aggregate
from utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class AggregationResult:
    """Outcome of one aggregation round."""
    global_weights: dict
    num_clients: int
    aggregation_time: float   # seconds


class FederatedServer(ABC):
    """Abstract base class for federated learning servers."""

    def __init__(
        self,
        global_model: nn.Module,
        num_clients: int = 10,
        device: str = "cpu",
    ) -> None:
        self.global_model = global_model.to(device)
        self.num_clients = num_clients
        self.device = device

    @abstractmethod
    def aggregate(
        self,
        client_weights: list,
        client_sizes: list,
    ) -> AggregationResult:
        """Aggregate client updates into the global model."""

    def select_clients(self, round_num: int) -> list:
        """Return client IDs to participate in this round.

        v1: all clients participate every round.
        """
        return list(range(self.num_clients))

    def broadcast(self) -> dict:
        """Return a deep copy of the current global model state_dict."""
        return copy.deepcopy(self.global_model.state_dict())


class FedAvgServer(FederatedServer):
    """FedAvg server: weighted average aggregation (McMahan et al., 2017)."""

    def aggregate(
        self,
        client_weights: list,
        client_sizes: list,
    ) -> AggregationResult:
        t0 = time.time()
        aggregated = fedavg_aggregate(client_weights, client_sizes)
        self.global_model.load_state_dict(aggregated)
        elapsed = time.time() - t0
        logger.debug(
            "[FedAvg] Aggregated %d clients in %.3fs", len(client_weights), elapsed
        )
        return AggregationResult(
            global_weights=aggregated,
            num_clients=len(client_weights),
            aggregation_time=elapsed,
        )


class FedProxServer(FederatedServer):
    """FedProx server.

    Aggregation is identical to FedAvg. The proximal penalty is applied
    CLIENT-SIDE during local training using ``mu``.
    """

    def __init__(
        self,
        global_model: nn.Module,
        num_clients: int = 10,
        device: str = "cpu",
        mu: float = 0.01,
    ) -> None:
        super().__init__(global_model, num_clients, device)
        self.mu = mu
        # Keep a reference to current global weights for clients.
        self.global_weights: dict = copy.deepcopy(global_model.state_dict())

    def aggregate(
        self,
        client_weights: list,
        client_sizes: list,
    ) -> AggregationResult:
        t0 = time.time()
        aggregated = fedprox_aggregate(
            client_weights, client_sizes, self.global_weights, self.mu
        )
        self.global_model.load_state_dict(aggregated)
        self.global_weights = copy.deepcopy(aggregated)
        elapsed = time.time() - t0
        logger.debug(
            "[FedProx] Aggregated %d clients in %.3fs (mu=%.4f)",
            len(client_weights),
            elapsed,
            self.mu,
        )
        return AggregationResult(
            global_weights=aggregated,
            num_clients=len(client_weights),
            aggregation_time=elapsed,
        )

    def broadcast(self) -> dict:
        """Return a deep copy of the global state_dict and refresh stored weights."""
        weights = super().broadcast()
        self.global_weights = copy.deepcopy(weights)
        return weights
