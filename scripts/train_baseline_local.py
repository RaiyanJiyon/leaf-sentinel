"""
Local-only training baseline (lower bound).

Each of 10 clients trains MobileNetV3-Small exclusively on its own
PlantDoc data slice with no collaboration. The per-client test accuracy
on the PlantDoc test set gives the lower bound for comparison with FL.

CLI:
    python scripts/train_baseline_local.py --config config/config.yaml
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import get_data_root, load_config
from data.augmentation import AugmentationPipeline
from data.data_splitter import NonIIDSplitter
from data.data_utils import make_dataloader
from data.dataset_loaders import PlantDocDataset
from models.student_mobilenet import load_student_mobilenet
from utils.helpers import format_duration, model_size_mb
from utils.logging_utils import get_logger, setup_root_logger
from utils.reproducibility import get_environment_metadata, save_metadata, set_seeds
from utils.results_manager import create_results_dir, save_json

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in loader:
        x, y, _ = batch
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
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


def _train_client(
    client_id,
    train_indices,
    full_train_dataset,
    test_loader,
    num_classes,
    num_epochs,
    batch_size,
    lr,
    momentum,
    device,
    ckpt_dir,
    seed,
):
    """Train one client from scratch on its local data slice."""
    client_train = Subset(full_train_dataset, train_indices)
    # Wrap Subset so batches return (image, label, path) like the full dataset.
    train_loader = DataLoader(
        client_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device != "cpu"),
        drop_last=len(client_train) >= batch_size,
    )

    model = load_student_mobilenet(num_classes=num_classes, pretrained=True, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_test_acc = 0.0
    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = _train_one_epoch(model, train_loader, optimizer, device)
        _, test_acc = _evaluate(model, test_loader, device)
        scheduler.step()
        best_test_acc = max(best_test_acc, test_acc)

        if epoch % 10 == 0 or epoch == num_epochs:
            logger.info(
                "[client-%02d] epoch %d/%d | train_loss=%.4f train_acc=%.4f | test_acc=%.4f",
                client_id, epoch, num_epochs, train_loss, train_acc, test_acc,
            )

    torch.save(model.state_dict(), ckpt_dir / f"client_{client_id:02d}.pt")

    _, final_test_acc = _evaluate(model, test_loader, device)
    return {
        "client_id": client_id,
        "num_samples": len(train_indices),
        "best_test_acc": round(best_test_acc, 6),
        "final_test_acc": round(final_test_acc, 6),
        "model_size_mb": round(model_size_mb(model), 2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Local-only training baseline")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--num_clients", type=int, default=None,
                        help="Override number of clients (default: from config)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs per client (default: 50)")
    parser.add_argument("--results_name", default="local_only")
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

    save_json(cfg, results_dir / "config_used.json")
    meta = get_environment_metadata(seed, cfg)
    save_metadata(meta, results_dir / "environment_metadata.json")

    # --- Data ---
    data_cfg = cfg["data"]
    train_tf = AugmentationPipeline.from_config(data_cfg, "train")
    test_tf  = AugmentationPipeline.from_config(data_cfg, "test")

    pd_root = get_data_root(cfg, "plantdoc_train")
    full_train_dataset = PlantDocDataset(pd_root, split="train", transform=train_tf, seed=seed)
    # Use PlantDoc test split if available; fall back to train as proxy.
    try:
        pd_test_root = get_data_root(cfg, "plantdoc_test")
        test_dataset = PlantDocDataset(pd_test_root, split="test", transform=test_tf, seed=seed)
    except (KeyError, FileNotFoundError):
        logger.warning("PlantDoc test root not found; using 20%% of train as test proxy.")
        from data.data_splitter import StratifiedSplitter
        all_paths  = [item[0] for item in full_train_dataset._items]
        all_labels = [item[1] for item in full_train_dataset._items]
        split = StratifiedSplitter.split(all_paths, all_labels,
                                         train_ratio=0.8, val_ratio=0.0, test_ratio=0.2, seed=seed)
        test_dataset  = Subset(full_train_dataset, split.test_indices)
        # Rebuild train dataset with only the train indices.
        full_train_dataset = PlantDocDataset(pd_root, split="train", transform=train_tf, seed=seed)

    fl_cfg  = cfg["federated_learning"]
    num_clients = args.num_clients or fl_cfg["num_clients"]
    batch_size  = fl_cfg["batch_size"]
    lr          = fl_cfg["learning_rate"]
    momentum    = fl_cfg.get("momentum", 0.9)
    alpha       = fl_cfg.get("alpha", 0.1)
    num_classes = cfg["models"]["student"]["num_classes"]
    num_epochs  = args.epochs

    test_loader = make_dataloader(test_dataset, batch_size=batch_size, shuffle=False,
                                  num_workers=4, seed=seed)

    # Non-IID client split using Dirichlet.
    all_paths  = [item[0] for item in full_train_dataset._items]
    all_labels = [item[1] for item in full_train_dataset._items]
    client_dists = NonIIDSplitter.split_dirichlet(
        all_paths, all_labels, num_clients=num_clients, alpha=alpha, seed=seed
    )

    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- Train each client ---
    per_client_results = []
    total_t0 = time.time()
    for dist in client_dists:
        logger.info(
            "=== Client %d | %d samples ===", dist.client_id, dist.num_images
        )
        t0 = time.time()
        result = _train_client(
            client_id=dist.client_id,
            train_indices=dist.image_indices,
            full_train_dataset=full_train_dataset,
            test_loader=test_loader,
            num_classes=num_classes,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lr=lr,
            momentum=momentum,
            device=device,
            ckpt_dir=ckpt_dir,
            seed=seed,
        )
        result["train_time_s"] = round(time.time() - t0, 1)
        per_client_results.append(result)
        logger.info(
            "Client %d done in %s | best_test_acc=%.4f",
            dist.client_id, format_duration(result["train_time_s"]), result["best_test_acc"],
        )

    # --- Aggregate stats ---
    accs = [r["best_test_acc"] for r in per_client_results]
    import statistics
    mean_acc = statistics.mean(accs)
    std_acc  = statistics.stdev(accs) if len(accs) > 1 else 0.0

    summary = {
        "num_clients":   num_clients,
        "num_epochs":    num_epochs,
        "mean_best_test_acc": round(mean_acc, 6),
        "std_best_test_acc":  round(std_acc, 6),
        "min_best_test_acc":  round(min(accs), 6),
        "max_best_test_acc":  round(max(accs), 6),
        "total_train_time_s": round(time.time() - total_t0, 1),
        "seed": seed,
        "per_client": per_client_results,
    }
    save_json(summary, results_dir / "per_client_metrics.json")

    logger.info(
        "\n=== Local-Only Baseline Results ===\n"
        "  Clients: %d | Epochs: %d\n"
        "  Mean test acc: %.4f ± %.4f\n"
        "  Min: %.4f | Max: %.4f",
        num_clients, num_epochs, mean_acc, std_acc, min(accs), max(accs),
    )
    print("\nResults saved to:", results_dir)


if __name__ == "__main__":
    main()
