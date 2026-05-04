"""
utils/results_manager.py
------------------------
Results directory management and per-row CSV logging.
Every experiment gets a unique timestamped directory under results/.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.logging_utils import get_logger

logger = get_logger(__name__)


def create_results_dir(root: str | Path, experiment_name: str) -> Path:
    """
    Create a timestamped results directory for a single experiment.

    Layout created:
        results/{experiment_name}_{YYYY-MM-DD_HH-MM-SS}/
        ├── visualizations/
        └── checkpoints/

    Args:
        root:            Root results directory (e.g. './results').
        experiment_name: Short descriptive name (e.g. 'fedprox_noniid_kd').

    Returns:
        Path to the created experiment directory.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    exp_dir = Path(root) / f"{experiment_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "visualizations").mkdir(exist_ok=True)
    (exp_dir / "checkpoints").mkdir(exist_ok=True)
    logger.info("Results directory created: %s", exp_dir)
    return exp_dir


def append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    """
    Append a single row to a CSV file.  The header is written automatically
    on the first call (when the file does not yet exist).

    Args:
        csv_path: Path to the target .csv file.
        row:      Dict mapping column names to values.
    """
    csv_path = Path(csv_path)
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_json(data: dict[str, Any], path: Path) -> None:
    """
    Write a dict as indented JSON.

    Args:
        data: Data to serialise.
        path: Destination .json file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.debug("JSON saved: %s", path)


def load_json(path: Path) -> dict[str, Any]:
    """
    Load a JSON file.

    Args:
        path: Path to the .json file.

    Returns:
        Deserialised dict.

    Raises:
        FileNotFoundError: With an informative message if the file is absent.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r") as f:
        return json.load(f)
