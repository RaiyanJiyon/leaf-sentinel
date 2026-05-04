"""
Experiment configuration dataclass and the canonical EXPERIMENT_SUITE.

Each ExperimentConfig maps to one federated training run with a unique
combination of algorithm, data distribution, and KD flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    """Single experiment specification."""
    name: str
    algorithm: str           # 'fedavg' | 'fedprox'
    iid_mode: bool
    use_kd: bool
    use_adaptive_kd: bool = False
    num_rounds: int = 100
    local_epochs: int = 5
    seed: int = 42
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "name":            self.name,
            "algorithm":       self.algorithm,
            "iid_mode":        self.iid_mode,
            "use_kd":          self.use_kd,
            "use_adaptive_kd": self.use_adaptive_kd,
            "num_rounds":      self.num_rounds,
            "local_epochs":    self.local_epochs,
            "seed":            self.seed,
            "notes":           self.notes,
        }


# ---------------------------------------------------------------------------
# Canonical experiment suite (6 required experiments)
# ---------------------------------------------------------------------------
EXPERIMENT_SUITE: list[ExperimentConfig] = [
    ExperimentConfig(
        name="fedavg_iid_nokd",
        algorithm="fedavg",
        iid_mode=True,
        use_kd=False,
        notes="FedAvg IID – no KD (reference IID ceiling)",
    ),
    ExperimentConfig(
        name="fedavg_noniid_nokd",
        algorithm="fedavg",
        iid_mode=False,
        use_kd=False,
        notes="FedAvg non-IID – no KD (base non-IID)",
    ),
    ExperimentConfig(
        name="fedprox_noniid_nokd",
        algorithm="fedprox",
        iid_mode=False,
        use_kd=False,
        notes="FedProx non-IID – no KD (proximal regularisation only)",
    ),
    ExperimentConfig(
        name="fedavg_iid_kd",
        algorithm="fedavg",
        iid_mode=True,
        use_kd=True,
        notes="FedAvg IID + KD",
    ),
    ExperimentConfig(
        name="fedavg_noniid_kd",
        algorithm="fedavg",
        iid_mode=False,
        use_kd=True,
        notes="FedAvg non-IID + KD",
    ),
    ExperimentConfig(
        name="fedprox_noniid_kd",
        algorithm="fedprox",
        iid_mode=False,
        use_kd=True,
        notes="FedProx non-IID + KD (full system)",
    ),
]

# Lookup by name for quick access.
EXPERIMENT_MAP: dict[str, ExperimentConfig] = {e.name: e for e in EXPERIMENT_SUITE}


def get_experiment(name: str) -> ExperimentConfig:
    """Return an ExperimentConfig by name. Raises KeyError if not found."""
    if name not in EXPERIMENT_MAP:
        valid = ", ".join(EXPERIMENT_MAP.keys())
        raise KeyError(f"Unknown experiment '{name}'. Valid: {valid}")
    return EXPERIMENT_MAP[name]
