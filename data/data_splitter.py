"""
data/data_splitter.py
---------------------
Stratified train/val/test splits and Dirichlet non-IID client distributions.

Usage:
    items = PlantVillageDataset.scan_directory(root)
    paths, labels = [i[0] for i in items], [i[1] for i in items]

    split = StratifiedSplitter.split(paths, labels, seed=42)
    dists = NonIIDSplitter.split_dirichlet(paths, labels, num_clients=10, alpha=0.1, seed=42)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger(__name__)

# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class DataSplit:
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]
    split_ratios: dict[str, float]
    seed: int


@dataclass
class ClientDistribution:
    client_id: int
    image_indices: list[int]
    class_distribution: dict[int, int] = field(default_factory=dict)
    num_images: int = 0

    def __post_init__(self) -> None:
        self.num_images = len(self.image_indices)


# ── StratifiedSplitter ────────────────────────────────────────────────────────

class StratifiedSplitter:
    """Stratified train / val / test split that preserves class proportions."""

    @staticmethod
    def split(
        image_paths: list[Path],
        labels: list[int],
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        seed: int = 42,
        save_dir: Path | None = None,
    ) -> DataSplit:
        """
        Stratified 3-way split.

        Args:
            image_paths: Full list of image paths (all splits combined).
            labels:      Corresponding integer label IDs.
            train_ratio: Fraction of data for training.
            val_ratio:   Fraction for validation.
            test_ratio:  Fraction for test.
            seed:        Random seed for reproducibility.
            save_dir:    If provided, saves split JSON to
                         save_dir/plantvillage_split.json.

        Returns:
            DataSplit with train/val/test index lists.

        Raises:
            ValueError: If ratios don't sum to ~1.0 (tolerance 1e-6).
        """
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.6f}"
            )

        n = len(image_paths)
        indices = list(range(n))

        # First split off test set
        test_frac = test_ratio
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
        trainval_idx, test_idx = next(sss1.split(indices, labels))

        # Then split remaining into train / val
        labels_trainval = [labels[i] for i in trainval_idx]
        val_frac = val_ratio / (train_ratio + val_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        local_train_idx, local_val_idx = next(
            sss2.split(list(range(len(trainval_idx))), labels_trainval)
        )

        train_idx = [int(trainval_idx[i]) for i in local_train_idx]
        val_idx = [int(trainval_idx[i]) for i in local_val_idx]
        test_idx = [int(i) for i in test_idx]

        ds = DataSplit(
            train_indices=sorted(train_idx),
            val_indices=sorted(val_idx),
            test_indices=sorted(test_idx),
            split_ratios={
                "train": train_ratio,
                "val": val_ratio,
                "test": test_ratio,
            },
            seed=seed,
        )

        logger.info(
            "Stratified split: train=%d, val=%d, test=%d (seed=%d)",
            len(ds.train_indices), len(ds.val_indices), len(ds.test_indices), seed,
        )

        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            out = save_dir / "plantvillage_split.json"
            with out.open("w") as f:
                json.dump(
                    {
                        "train": ds.train_indices,
                        "val": ds.val_indices,
                        "test": ds.test_indices,
                        "split_ratios": ds.split_ratios,
                        "seed": ds.seed,
                        "total": n,
                    },
                    f,
                    indent=2,
                )
            logger.info("Split saved to %s", out)

        return ds


# ── NonIIDSplitter ────────────────────────────────────────────────────────────

class NonIIDSplitter:
    """Dirichlet and IID federated client data splits."""

    @staticmethod
    def split_dirichlet(
        image_paths: list[Path],
        labels: list[int],
        num_clients: int = 10,
        alpha: float = 0.1,
        seed: int = 42,
        save_dir: Path | None = None,
    ) -> list[ClientDistribution]:
        """
        Assign training images to clients using Dirichlet(alpha) distribution.

        Small alpha → high heterogeneity (each client sees few classes).
        Large alpha → approaches IID.

        Args:
            image_paths:  Full item list (training split only).
            labels:       Corresponding label IDs.
            num_clients:  Number of FL clients.
            alpha:        Dirichlet concentration parameter.
            seed:         Reproducibility seed.
            save_dir:     If provided, saves distribution JSON to
                          save_dir/non_iid_alpha{alpha}_seed{seed}.json.

        Returns:
            List of ClientDistribution, one per client.
        """
        rng = np.random.default_rng(seed)
        n = len(labels)
        labels_arr = np.array(labels)
        unique_classes = np.unique(labels_arr)

        client_indices: list[list[int]] = [[] for _ in range(num_clients)]

        for cls in unique_classes:
            cls_idxs = np.where(labels_arr == cls)[0].tolist()
            rng.shuffle(cls_idxs)
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            # Ensure no client gets 0 images for this class if enough samples exist
            proportions = np.maximum(proportions, 1e-6)
            proportions /= proportions.sum()
            sizes = (proportions * len(cls_idxs)).astype(int)
            # Distribute remainder
            remainder = len(cls_idxs) - sizes.sum()
            for i in range(remainder):
                sizes[i % num_clients] += 1
            cursor = 0
            for cid, sz in enumerate(sizes):
                client_indices[cid].extend(cls_idxs[cursor: cursor + sz])
                cursor += sz

        distributions: list[ClientDistribution] = []
        for cid, idxs in enumerate(client_indices):
            rng.shuffle(np.array(idxs))  # Shuffle within client
            cls_dist: dict[int, int] = {}
            for i in idxs:
                lbl = int(labels_arr[i])
                cls_dist[lbl] = cls_dist.get(lbl, 0) + 1
            distributions.append(
                ClientDistribution(
                    client_id=cid,
                    image_indices=[int(i) for i in idxs],
                    class_distribution=cls_dist,
                )
            )

        log_client_distributions(distributions)
        _maybe_save_distributions(
            distributions, save_dir, f"non_iid_alpha{alpha}_seed{seed}.json"
        )
        return distributions

    @staticmethod
    def split_iid(
        image_paths: list[Path],
        labels: list[int],
        num_clients: int = 10,
        seed: int = 42,
        save_dir: Path | None = None,
    ) -> list[ClientDistribution]:
        """
        Evenly distribute shuffled images across clients (IID baseline).

        Args:
            image_paths: Full item list (training split only).
            labels:      Corresponding label IDs.
            num_clients: Number of FL clients.
            seed:        Reproducibility seed.
            save_dir:    If provided, saves distribution JSON.

        Returns:
            List of ClientDistribution, one per client.
        """
        rng = np.random.default_rng(seed)
        labels_arr = np.array(labels)
        n = len(labels)
        idxs = np.arange(n)
        rng.shuffle(idxs)

        chunks = np.array_split(idxs, num_clients)
        distributions: list[ClientDistribution] = []
        for cid, chunk in enumerate(chunks):
            cls_dist: dict[int, int] = {}
            for i in chunk:
                lbl = int(labels_arr[i])
                cls_dist[lbl] = cls_dist.get(lbl, 0) + 1
            distributions.append(
                ClientDistribution(
                    client_id=cid,
                    image_indices=[int(i) for i in chunk],
                    class_distribution=cls_dist,
                )
            )

        log_client_distributions(distributions)
        _maybe_save_distributions(distributions, save_dir, f"iid_seed{seed}.json")
        return distributions


# ── Helpers ───────────────────────────────────────────────────────────────────

def log_client_distributions(distributions: list[ClientDistribution]) -> None:
    """Log summary statistics for client distributions."""
    sizes = [d.num_images for d in distributions]
    class_counts = [len(d.class_distribution) for d in distributions]
    logger.info(
        "Client distribution summary: "
        "images per client — min=%d max=%d mean=%.1f | "
        "classes per client — min=%d max=%d mean=%.1f",
        min(sizes), max(sizes), sum(sizes) / len(sizes),
        min(class_counts), max(class_counts), sum(class_counts) / len(class_counts),
    )


def _maybe_save_distributions(
    distributions: list[ClientDistribution],
    save_dir: Path | None,
    filename: str,
) -> None:
    if save_dir is None:
        return
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / filename
    payload = [
        {
            "client_id": d.client_id,
            "num_images": d.num_images,
            "class_distribution": {str(k): v for k, v in d.class_distribution.items()},
        }
        for d in distributions
    ]
    with out.open("w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Client distributions saved to %s", out)
