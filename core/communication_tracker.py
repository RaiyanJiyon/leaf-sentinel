"""
Communication cost tracker for federated learning experiments.

Logs per-round upload costs and produces a summary with time estimates
at common bandwidth levels.
"""

import csv
from pathlib import Path
from typing import List, Dict

from utils.logging_utils import get_logger

logger = get_logger(__name__)

# Bandwidth presets for time estimation (Mbps → MB/s).
_BANDWIDTH_PRESETS_MBPS = [0.5, 1.0, 2.0, 5.0]


class CommunicationTracker:
    """Tracks model upload costs across federated learning rounds."""

    def __init__(self, num_clients: int, model_size_mb: float) -> None:
        """
        Args:
            num_clients:    Total number of clients in the experiment.
            model_size_mb:  Size of the model (student) in MB.
        """
        self.num_clients = num_clients
        self.model_size_mb = model_size_mb
        self._log: List[Dict] = []
        self._cumulative_mb: float = 0.0

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_round(self, round_num: int, client_ids: list) -> None:
        """Record communication cost for one round.

        Args:
            round_num:  Zero-based round index.
            client_ids: List of client IDs that participated.
        """
        n_selected = len(client_ids)
        upload_mb = n_selected * self.model_size_mb
        self._cumulative_mb += upload_mb
        self._log.append(
            {
                "round": round_num,
                "num_clients": n_selected,
                "upload_mb": round(upload_mb, 4),
                "cumulative_mb": round(self._cumulative_mb, 4),
            }
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def get_summary(self) -> dict:
        """Return a summary dict with totals and bandwidth-based time estimates.

        Returns:
            Dict with keys:
              - ``total_upload_mb``
              - ``per_client_mb``
              - ``time_estimates``: dict mapping Mbps → hours
        """
        total_mb = self._cumulative_mb
        per_client_mb = total_mb / max(self.num_clients, 1)

        time_estimates: Dict[str, float] = {}
        for mbps in _BANDWIDTH_PRESETS_MBPS:
            mb_per_second = (mbps * 1024 / 8) / 1024  # MB/s
            hours = total_mb / mb_per_second / 3600
            time_estimates[f"{mbps}Mbps"] = round(hours, 4)

        return {
            "total_upload_mb": round(total_mb, 4),
            "per_client_mb": round(per_client_mb, 4),
            "time_estimates": time_estimates,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, output_path: Path) -> None:
        """Write the per-round log to a CSV file.

        Columns: round, num_clients, upload_mb, cumulative_mb

        Args:
            output_path: Destination CSV path (parent directory must exist).
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = ["round", "num_clients", "upload_mb", "cumulative_mb"]
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._log)

        logger.info("[CommunicationTracker] Saved %d rows to %s", len(self._log), output_path)
