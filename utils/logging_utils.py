"""
utils/logging_utils.py
----------------------
Centralised logging setup.  Every module calls get_logger(__name__) to
obtain a consistently-formatted logger.  Call setup_root_logger() once
at the top of any main script to attach file + console handlers.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """
    Return a logger with the given name.

    If log_file is provided a FileHandler is added to *this* logger only.
    Normally you should call setup_root_logger() once instead and let
    all child loggers inherit its handlers.

    Args:
        name:     Logger name, typically __name__.
        log_file: Optional path to write log output to.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if get_logger is called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler (INFO+)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Optional file handler (DEBUG+)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def setup_root_logger(log_dir: Path, level: str = "INFO") -> None:
    """
    Configure the root logger with a console handler and a rotating file
    handler.  Call this **once** at the very start of a training script so
    that all child loggers (data, models, core, …) inherit the handlers.

    Args:
        log_dir: Directory to write training.log into.
        level:   Minimum log level: 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR'.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # handlers control effective level

    # Remove any pre-existing handlers (avoid duplicates in notebooks)
    root.handlers.clear()

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(numeric_level)
    ch.setFormatter(formatter)
    root.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_dir / "training.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    root.addHandler(fh)
