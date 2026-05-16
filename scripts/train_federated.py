"""
Federated training entry point.

Wraps build_trainer_from_config with full CLI arg support so each
experiment can be launched as a single command.

CLI examples:
    python scripts/train_federated.py \\
        --config config/config.yaml \\
        --algorithm fedavg \\
        --iid true \\
        --use_kd false \\
        --num_rounds 1 \\
        --local_epochs 1 \\
        --experiment_name smoke_test_phase5

    python scripts/train_federated.py \\
        --config config/config.yaml \\
        --algorithm fedprox \\
        --iid false \\
        --use_kd true \\
        --experiment_name fedprox_noniid_kd
"""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import load_config, save_config
from core.federated_training import build_trainer_from_config
from utils.logging_utils import get_logger, setup_root_logger
from utils.reproducibility import get_environment_metadata, save_metadata, set_seeds
from utils.results_manager import create_results_dir, save_json

logger = get_logger(__name__)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (in-place) and return base."""
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def _str_to_bool(v: str) -> bool:
    return v.lower() in ("1", "true", "yes", "y")


def parse_args():
    p = argparse.ArgumentParser(description="Federated training runner")
    p.add_argument("--config", default="config/config.yaml",
                   help="Path to base config.yaml")
    p.add_argument("--experiment-config", dest="experiment_config", default=None,
                   help="Path to an ablation/experiment YAML to overlay on base config")
    p.add_argument("--algorithm", choices=["fedavg", "fedprox"], default=None,
                   help="Aggregation algorithm (overrides config)")
    p.add_argument("--iid", type=_str_to_bool, default=None,
                   help="IID data split: true/false (overrides config)")
    p.add_argument("--use_kd", type=_str_to_bool, default=None,
                   help="Use knowledge distillation: true/false (overrides config)")
    p.add_argument("--use_adaptive_kd", type=_str_to_bool, default=None,
                   help="Use adaptive KD loss (overrides config)")
    p.add_argument("--num_rounds", type=int, default=None,
                   help="Number of FL rounds (overrides config)")
    p.add_argument("--local_epochs", type=int, default=None,
                   help="Local epochs per round (overrides config)")
    p.add_argument("--num_clients", type=int, default=None,
                   help="Number of FL clients (overrides config)")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Batch size (overrides config)")
    p.add_argument("--lr", type=float, default=None,
                   help="Learning rate (overrides config)")
    p.add_argument("--experiment_name", default=None,
                   help="Subdirectory name under results root")
    p.add_argument("--results_root", default=None,
                   help="Override results root from config")
    return p.parse_args()


def apply_overrides(cfg: dict, args) -> dict:
    """Apply CLI overrides onto the loaded config dict."""
    fl = cfg.setdefault("federated_learning", {})
    if args.algorithm     is not None: fl["algorithm"]     = args.algorithm
    if args.num_rounds    is not None: fl["num_rounds"]     = args.num_rounds
    if args.local_epochs  is not None: fl["local_epochs"]   = args.local_epochs
    if args.num_clients   is not None: fl["num_clients"]    = args.num_clients
    if args.batch_size    is not None: fl["batch_size"]     = args.batch_size
    if args.lr            is not None: fl["learning_rate"]  = args.lr

    if args.iid         is not None: fl["iid_mode"]          = args.iid
    if args.use_kd is not None:
        fl["use_kd"] = args.use_kd
        # FederatedClient reads kd["enabled"], not fl["use_kd"], so propagate here.
        cfg.setdefault("knowledge_distillation", {})["enabled"] = args.use_kd
    if args.use_adaptive_kd is not None:
        fl["use_adaptive_kd"] = args.use_adaptive_kd
        cfg.setdefault("knowledge_distillation", {})["adaptive"] = args.use_adaptive_kd

    if args.results_root is not None:
        cfg.setdefault("results", {})["root"] = args.results_root

    return cfg


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    # Overlay ablation / experiment config if provided
    if args.experiment_config:
        exp_path = Path(args.experiment_config)
        if not exp_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        with exp_path.open() as f:
            exp_cfg = yaml.safe_load(f) or {}
        _deep_merge(cfg, exp_cfg)
        logger.info("Loaded experiment config overlay: %s", exp_path)

    cfg  = apply_overrides(cfg, args)

    seed   = cfg.get("environment", {}).get("seed", 42)
    set_seeds(seed)

    experiment_name = args.experiment_name or cfg["federated_learning"].get("algorithm", "fl_run")
    results_dir = create_results_dir(cfg["results"]["root"], experiment_name)

    setup_root_logger(results_dir)
    logger.info("Experiment: %s | results: %s", experiment_name, results_dir)

    # Persist a copy of the effective config.
    save_config(cfg, results_dir / "config_used.yaml")
    save_json(cfg, results_dir / "config_used.json")

    meta = get_environment_metadata(seed, cfg)
    save_metadata(meta, results_dir / "environment_metadata.json")

    fl = cfg["federated_learning"]
    logger.info(
        "FL setup | algo=%s | iid=%s | use_kd=%s | rounds=%s | clients=%s | local_epochs=%s",
        fl.get("algorithm"), fl.get("iid_mode"), fl.get("use_kd"),
        fl.get("num_rounds"), fl.get("num_clients"), fl.get("local_epochs"),
    )

    # --- Build and run ---
    t0 = time.time()
    trainer = build_trainer_from_config(cfg, results_dir)
    history = trainer.run()
    elapsed = time.time() - t0

    # --- Persist metrics ---
    final_round = len(history["round"])  # round_num is 0-indexed; count = len
    final_metrics = {
        "experiment_name":  experiment_name,
        "algorithm":        fl.get("algorithm"),
        "iid_mode":         fl.get("iid_mode"),
        "use_kd":           fl.get("use_kd"),
        "num_rounds":       final_round,
        "num_clients":      fl.get("num_clients"),
        "local_epochs":     fl.get("local_epochs"),
        "final_mean_loss":  round(history["mean_train_loss"][-1], 6) if history["mean_train_loss"] else None,
        "final_mean_acc":   round(history["mean_train_acc"][-1],  6) if history["mean_train_acc"]  else None,
        "final_target_acc": round(history["target_acc"][-1],      6) if history["target_acc"]      else None,
        "final_target_f1":  round(history["target_f1"][-1],       6) if history["target_f1"]       else None,
        "final_source_acc": round(history["source_acc"][-1],      6) if history["source_acc"]      else None,
        "total_train_time_s": round(elapsed, 1),
        "seed": seed,
    }
    save_json(final_metrics, results_dir / "final_metrics.json")

    # Human-readable summary table
    sep = "=" * 55
    print(f"\n{sep}")
    print(f"  Experiment : {experiment_name}")
    print(f"  Algorithm  : {fl.get('algorithm')}  IID={fl.get('iid_mode')}  KD={fl.get('use_kd')}")
    print(f"  Rounds     : {final_round}   Clients: {fl.get('num_clients')}")
    print(sep)
    print(f"  Source val acc : {final_metrics['final_source_acc']}")
    print(f"  Target acc     : {final_metrics['final_target_acc']}")
    print(f"  Target F1      : {final_metrics['final_target_f1']}")
    print(f"  Train time     : {elapsed:.1f}s")
    print(f"{sep}")
    print(f"Results dir: {results_dir}\n")


if __name__ == "__main__":
    main()
