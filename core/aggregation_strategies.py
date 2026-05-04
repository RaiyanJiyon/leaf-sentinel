"""
Standalone aggregation functions used by FederatedServer subclasses.

Both functions implement weighted averaging of client model weights.
The proximal penalty in FedProx is applied CLIENT-SIDE during local training;
server-side aggregation is identical to FedAvg.
"""

import torch
from torch import Tensor


def fedavg_aggregate(
    client_weights: list,
    client_sizes: list,
) -> dict:
    """Compute the weighted average of client model weights (FedAvg).

    Args:
        client_weights: List of state_dicts (one per client).
        client_sizes:   Number of training samples per client.

    Returns:
        Aggregated global state_dict with the same keys as each client dict.
    """
    if len(client_weights) != len(client_sizes):
        raise ValueError(
            f"client_weights and client_sizes must have the same length, "
            f"got {len(client_weights)} and {len(client_sizes)}"
        )
    if not client_weights:
        raise ValueError("client_weights must not be empty")

    total = sum(client_sizes)
    if total == 0:
        raise ValueError("Sum of client_sizes must be > 0")

    aggregated: dict[str, Tensor] = {}
    for key in client_weights[0]:
        weighted = torch.stack(
            [
                client_weights[i][key].float() * (client_sizes[i] / total)
                for i in range(len(client_weights))
            ]
        ).sum(dim=0)
        aggregated[key] = weighted.to(client_weights[0][key].dtype)

    return aggregated


def fedprox_aggregate(
    client_weights: list,
    client_sizes: list,
    global_weights: dict,
    mu: float,
) -> dict:
    """FedProx server-side aggregation (identical to FedAvg).

    The proximal penalty ``(mu/2) * ||w - w_global||^2`` is applied by
    clients during their LOCAL training step; the server simply averages
    the received updates exactly as in FedAvg.

    Args:
        client_weights: List of state_dicts from clients.
        client_sizes:   Number of training samples per client.
        global_weights: Current global state_dict (unused in aggregation,
                        kept for interface consistency / future extensions).
        mu:             Proximal coefficient (unused server-side).

    Returns:
        Aggregated global state_dict.
    """
    # Server aggregation is the same weighted average.
    return fedavg_aggregate(client_weights, client_sizes)
