"""
Experiment manager: runs one or many ExperimentConfig objects sequentially.

Usage (from Python):
    from experiments.experiment_config import EXPERIMENT_SUITE
    from experiments.experiment_manager import ExperimentRunner

    runner = ExperimentRunner(base_config=cfg, results_root=Path("results"))
    results = runner.run_batch(EXPERIMENT_SUITE)
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

from experiments.experiment_config import ExperimentConfig
from utils.logging_utils import get_logger
from utils.reproducibility import set_seeds
from utils.results_manager import create_results_dir, save_json

logger = get_logger(__name__)


class ExperimentRunner:
    """Run FL experiments from ExperimentConfig objects."""

    def __init__(self, base_config: dict, results_root: Path) -> None:
        """
        Args:
            base_config:  Loaded config dict (will not be mutated).
            results_root: Root directory; each experiment saves to a subdirectory.
        """
        self._base_cfg = base_config
        self._results_root = Path(results_root)

    # ------------------------------------------------------------------
    # Single experiment
    # ------------------------------------------------------------------

    def run_experiment(self, exp: ExperimentConfig) -> dict:
        """
        Apply exp settings on top of base_config, run FL training, return metrics.

        Returns a dict with at least:
            name, algorithm, iid_mode, use_kd,
            final_target_acc, final_source_acc, final_target_f1,
            total_train_time_s, results_dir (str)
        """
        # Deep-copy so overrides don't leak between experiments.
        cfg = copy.deepcopy(self._base_cfg)

        fl = cfg.setdefault("federated_learning", {})
        fl["algorithm"]       = exp.algorithm
        fl["iid_mode"]        = exp.iid_mode
        fl["use_kd"]          = exp.use_kd
        fl["use_adaptive_kd"] = exp.use_adaptive_kd
        fl["num_rounds"]      = exp.num_rounds
        fl["local_epochs"]    = exp.local_epochs

        # Propagate KD flags into the knowledge_distillation section,
        # which is what FederatedClient actually reads at runtime.
        kd = cfg.setdefault("knowledge_distillation", {})
        kd["enabled"]  = exp.use_kd
        kd["adaptive"] = exp.use_adaptive_kd

        set_seeds(exp.seed)

        results_dir = create_results_dir(self._results_root, exp.name)
        save_json(exp.to_dict(), results_dir / "experiment_config.json")

        logger.info(
            "--- Running experiment: %s | algo=%s iid=%s kd=%s rounds=%d ---",
            exp.name, exp.algorithm, exp.iid_mode, exp.use_kd, exp.num_rounds,
        )

        # Import here to avoid circular top-level imports.
        from core.federated_training import build_trainer_from_config

        t0 = time.time()
        trainer = build_trainer_from_config(cfg, results_dir)
        history = trainer.run()
        elapsed = time.time() - t0

        result = {
            "name":             exp.name,
            "algorithm":        exp.algorithm,
            "iid_mode":         exp.iid_mode,
            "use_kd":           exp.use_kd,
            "num_rounds":       len(history["round"]),  # round_num 0-indexed; count = len
            "final_mean_loss":  round(history["mean_train_loss"][-1], 6) if history["mean_train_loss"] else None,
            "final_mean_acc":   round(history["mean_train_acc"][-1],  6) if history["mean_train_acc"]  else None,
            "final_target_acc": round(history["target_acc"][-1],      6) if history["target_acc"]      else None,
            "final_target_f1":  round(history["target_f1"][-1],       6) if history["target_f1"]       else None,
            "final_source_acc": round(history["source_acc"][-1],      6) if history["source_acc"]      else None,
            "total_train_time_s": round(elapsed, 1),
            "results_dir":      str(results_dir),
            "seed":             exp.seed,
            "notes":            exp.notes,
        }
        save_json(result, results_dir / "final_metrics.json")

        logger.info(
            "--- Done: %s | target_acc=%.4f | time=%.1fs ---",
            exp.name,
            result["final_target_acc"] or 0.0,
            elapsed,
        )
        return result

    # ------------------------------------------------------------------
    # Batch experiments
    # ------------------------------------------------------------------

    def run_batch(self, experiments: list[ExperimentConfig]) -> list[dict]:
        """
        Run experiments sequentially. Prints a summary table when all finish.

        Returns list of result dicts (one per experiment).
        """
        all_results = []
        total_t0 = time.time()

        for i, exp in enumerate(experiments, 1):
            logger.info("=== Experiment %d/%d: %s ===", i, len(experiments), exp.name)
            try:
                result = self.run_experiment(exp)
                all_results.append(result)
            except Exception as exc:  # noqa: BLE001
                logger.error("Experiment %s FAILED: %s", exp.name, exc, exc_info=True)
                all_results.append({
                    "name": exp.name,
                    "error": str(exc),
                    "final_target_acc": None,
                    "final_source_acc": None,
                    "final_target_f1":  None,
                })

        total_elapsed = time.time() - total_t0
        save_json(all_results, self._results_root / "all_experiments_summary.json")
        self._print_summary(all_results, total_elapsed)
        return all_results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _print_summary(self, results: list[dict], elapsed: float) -> None:
        sep = "=" * 72
        print(f"\n{sep}")
        print(f"  EXPERIMENT BATCH COMPLETE  ({elapsed:.1f}s total)")
        print(sep)
        print(f"  {'Experiment':<30} {'Algorithm':<10} {'IID':<6} {'KD':<6} "
              f"{'SrcAcc':>7} {'TgtAcc':>7} {'TgtF1':>7}")
        print(f"  {'-'*66}")
        for r in results:
            if "error" in r:
                print(f"  {r['name']:<30}  ERROR: {r['error']}")
            else:
                src = f"{r['final_source_acc']:.4f}" if r.get("final_source_acc") is not None else "  N/A"
                tgt = f"{r['final_target_acc']:.4f}" if r.get("final_target_acc") is not None else "  N/A"
                f1  = f"{r['final_target_f1']:.4f}"  if r.get("final_target_f1")  is not None else "  N/A"
                print(f"  {r['name']:<30} {r.get('algorithm',''):<10} "
                      f"{str(r.get('iid_mode','')):<6} {str(r.get('use_kd','')):<6} "
                      f"{src:>7} {tgt:>7} {f1:>7}")
        print(sep)
        print(f"  Summary JSON: {self._results_root / 'all_experiments_summary.json'}\n")
