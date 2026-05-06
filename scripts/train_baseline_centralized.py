"""
Centralized training baseline (upper bound).

Trains teacher (ViT-Base) then student (MobileNetV3-Small via KD) on the
full PlantVillage dataset using a single centralised server.

CLI:
    python scripts/train_baseline_centralized.py --config config/config.yaml
    python scripts/train_baseline_centralized.py --config config/config.yaml \\
        --epochs_teacher 100 --epochs_student 100
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import get_data_root, load_config
from data.augmentation import AugmentationPipeline
from data.data_splitter import StratifiedSplitter
from data.data_utils import make_dataloader
from data.dataset_loaders import PlantDocDataset, PlantVillageDataset
from distillation.distillation_loss import KnowledgeDistillationLoss
from models.model_factory import get_teacher_and_student
from utils.helpers import format_duration, model_size_mb
from utils.logging_utils import get_logger, setup_root_logger
from utils.reproducibility import get_environment_metadata, save_metadata, set_seeds
from utils.results_manager import create_results_dir, save_json

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _train_one_epoch(model, loader, optimizer, device, teacher=None, kd_loss_fn=None):
    """Run one epoch. If teacher+kd_loss_fn are given, uses KD loss; else CE."""
    model.train()
    if teacher is not None:
        teacher.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        x, y, _ = batch
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if teacher is not None and kd_loss_fn is not None:
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = model(x)
            loss = kd_loss_fn(s_logits, y, t_logits)
            logits = s_logits
        else:
            logits = model(x)
            loss = F.cross_entropy(logits, y)

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            total_correct += (logits.argmax(1) == y).sum().item()
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@torch.no_grad()
def _evaluate(model, loader, device):
    """Top-1 accuracy and average CE loss."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        x, y, _ = batch
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(logits, y).item() * x.size(0)
        total_correct += (logits.argmax(1) == y).sum().item()
        total_samples += x.size(0)

    model.train()
    return (
        total_loss / max(total_samples, 1),
        total_correct / max(total_samples, 1),
    )


def _train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    num_epochs,
    device,
    ckpt_dir,
    model_name,
    teacher=None,
    kd_loss_fn=None,
    start_epoch: int = 1,
):
    """Full training loop with best-val-acc checkpointing."""
    best_val_acc = 0.0
    best_path = ckpt_dir / f"{model_name}_best.pt"

    # Advance scheduler to match the resumed epoch so LR is correct.
    if start_epoch > 1:
        for _ in range(start_epoch - 1):
            scheduler.step()
        logger.info("[%s] Resuming from epoch %d/%d", model_name, start_epoch, num_epochs)

    for epoch in range(start_epoch, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _train_one_epoch(
            model, train_loader, optimizer, device, teacher, kd_loss_fn
        )
        val_loss, val_acc = _evaluate(model, val_loader, device)

        if scheduler is not None:
            scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)

        if epoch % 10 == 0 or epoch == num_epochs:
            logger.info(
                "[%s] Epoch %d/%d | train_loss=%.4f train_acc=%.4f | "
                "val_loss=%.4f val_acc=%.4f | best=%.4f | %.1fs",
                model_name, epoch, num_epochs,
                train_loss, train_acc, val_loss, val_acc, best_val_acc,
                time.time() - t0,
            )

    # Load best weights back.
    model.load_state_dict(torch.load(best_path, weights_only=True))
    return best_val_acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Centralized training baseline")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--epochs_teacher", type=int, default=None,
                        help="Override teacher training epochs (default: 100)")
    parser.add_argument("--epochs_student", type=int, default=None,
                        help="Override student training epochs (default: 100)")
    parser.add_argument("--resume_teacher", default=None,
                        help="Path to teacher_best.pt to resume teacher training from")
    parser.add_argument("--start_epoch_teacher", type=int, default=1,
                        help="Epoch to resume teacher training from (default: 1)")
    parser.add_argument("--resume_student", default=None,
                        help="Path to student_best.pt to resume student training from")
    parser.add_argument("--start_epoch_student", type=int, default=1,
                        help="Epoch to resume student training from (default: 1)")
    parser.add_argument("--skip_teacher", action="store_true",
                        help="Skip teacher training entirely (requires --resume_teacher to load teacher weights)")
    parser.add_argument("--results_name", default="centralized")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("environment", {}).get("seed", 42)
    device = cfg.get("environment", {}).get("device", "cpu")
    set_seeds(seed)

    results_dir = create_results_dir(
        cfg["results"]["root"], args.results_name
    )
    setup_root_logger(results_dir)
    logger.info("Results dir: %s", results_dir)

    # Persist config copy and metadata.
    save_json(cfg, results_dir / "config_used.json")
    meta = get_environment_metadata(seed, cfg)
    save_metadata(meta, results_dir / "environment_metadata.json")

    # --- Data ---
    pv_root = get_data_root(cfg, "plantvillage")
    data_cfg = cfg["data"]
    train_tf = AugmentationPipeline.from_config(data_cfg, "train")
    test_tf = AugmentationPipeline.from_config(data_cfg, "test")

    all_items = PlantVillageDataset.scan_directory(pv_root)
    all_paths = [i[0] for i in all_items]
    all_labels = [i[1] for i in all_items]

    split = StratifiedSplitter.split(
        all_paths, all_labels,
        train_ratio=data_cfg["plantvillage_train_ratio"],
        val_ratio=data_cfg["plantvillage_val_ratio"],
        test_ratio=data_cfg["plantvillage_test_ratio"],
        seed=seed,
    )

    pv_train = PlantVillageDataset(pv_root, split.train_indices, transform=train_tf, seed=seed)
    pv_val   = PlantVillageDataset(pv_root, split.val_indices,   transform=test_tf,  seed=seed)

    batch_size = cfg["federated_learning"]["batch_size"]
    train_loader = make_dataloader(pv_train, batch_size=batch_size, shuffle=True,  num_workers=4, seed=seed)
    val_loader   = make_dataloader(pv_val,   batch_size=batch_size, shuffle=False, num_workers=4, seed=seed)

    # PlantDoc target eval.
    pd_root = get_data_root(cfg, "plantdoc_train")
    pd_test = PlantDocDataset(pd_root, split="train", transform=test_tf, seed=seed)
    pd_loader = make_dataloader(pd_test, batch_size=batch_size, shuffle=False, num_workers=4, seed=seed)

    # --- Models ---
    teacher, student = get_teacher_and_student(cfg, device=device)

    fl_cfg = cfg["federated_learning"]
    lr = fl_cfg["learning_rate"]
    momentum = fl_cfg.get("momentum", 0.9)

    epochs_teacher = args.epochs_teacher or 100
    epochs_student = args.epochs_student or 100

    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- Train teacher ---
    if args.resume_teacher:
        resume_path = Path(args.resume_teacher)
        logger.info("Resuming teacher from: %s (epoch %d)", resume_path, args.start_epoch_teacher)
        teacher.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))

    if args.skip_teacher:
        logger.info("=== Skipping teacher training (--skip_teacher) ===")
        best_teacher_val = float("nan")
    else:
        logger.info("=== Training teacher (epochs %d-%d) ===", args.start_epoch_teacher, epochs_teacher)
        t_optimizer = torch.optim.SGD(teacher.parameters(), lr=lr, momentum=momentum, weight_decay=1e-4)
        t_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(t_optimizer, T_max=epochs_teacher)
        t0 = time.time()
        best_teacher_val = _train_model(
            teacher, train_loader, val_loader,
            t_optimizer, t_scheduler, epochs_teacher, device,
            ckpt_dir, "teacher",
            start_epoch=args.start_epoch_teacher,
        )
        torch.save(teacher.state_dict(), ckpt_dir / "model_teacher.pt")
        logger.info("Teacher training done in %s | best_val_acc=%.4f", format_duration(time.time() - t0), best_teacher_val)

    # --- Train student via KD ---
    logger.info("=== Training student via KD (%d epochs) ===", epochs_student)
    kd_cfg = cfg["knowledge_distillation"]
    kd_loss = KnowledgeDistillationLoss(
        temperature=kd_cfg["temperature"], alpha=kd_cfg["alpha"]
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    if args.resume_student:
        resume_path = Path(args.resume_student)
        logger.info("Resuming student from: %s (epoch %d)", resume_path, args.start_epoch_student)
        student.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))

    s_optimizer = torch.optim.SGD(student.parameters(), lr=lr, momentum=momentum, weight_decay=1e-4)
    s_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(s_optimizer, T_max=epochs_student)
    t0 = time.time()
    best_student_val = _train_model(
        student, train_loader, val_loader,
        s_optimizer, s_scheduler, epochs_student, device,
        ckpt_dir, "student",
        teacher=teacher, kd_loss_fn=kd_loss,
        start_epoch=args.start_epoch_student,
    )
    torch.save(student.state_dict(), ckpt_dir / "model_student.pt")
    logger.info("Student training done in %s | best_val_acc=%.4f", format_duration(time.time() - t0), best_student_val)

    # --- Final evaluation ---
    logger.info("=== Final Evaluation ===")
    _, pv_val_acc   = _evaluate(student, val_loader, device)
    _, pd_target_acc = _evaluate(student, pd_loader, device)
    _, t_pv_val_acc  = _evaluate(teacher, val_loader, device)
    _, t_pd_acc      = _evaluate(teacher, pd_loader, device)

    metrics = {
        "teacher": {
            "source_val_acc": round(t_pv_val_acc, 6),
            "target_acc":     round(t_pd_acc, 6),
            "epochs":         epochs_teacher,
            "model_size_mb":  round(model_size_mb(teacher), 2),
        },
        "student": {
            "source_val_acc": round(pv_val_acc, 6),
            "target_acc":     round(pd_target_acc, 6),
            "epochs":         epochs_student,
            "model_size_mb":  round(model_size_mb(student), 2),
        },
        "domain_gap": round(pv_val_acc - pd_target_acc, 6),
        "seed": seed,
    }
    save_json(metrics, results_dir / "final_metrics.json")

    logger.info(
        "\n=== Centralized Baseline Results ===\n"
        "  Teacher: source_val=%.4f  target=%.4f\n"
        "  Student: source_val=%.4f  target=%.4f\n"
        "  Domain gap (student): %.4f",
        t_pv_val_acc, t_pd_acc,
        pv_val_acc, pd_target_acc,
        pv_val_acc - pd_target_acc,
    )
    print("\nResults saved to:", results_dir)


if __name__ == "__main__":
    main()
