"""
scripts/create_sample_subset.py
--------------------------------
Create data/sample_subset/ from full PlantVillage and PlantDoc datasets.

Usage:
    python scripts/create_sample_subset.py \
        --pv_root  "data/plantvillage dataset/color" \
        --pd_root  "data/platdoc dataset" \
        --per_class_pv 10 \
        --per_class_pd 5 \
        --seed 42

Output:
    data/sample_subset/
        plantvillage/<class>/   (10 images per class, 36 classes)
        plantdoc/
            train/<class>/      (5 images per class, 28 classes)
            test/<class>/       (5 images per class, where available)
        metadata.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import datetime
from pathlib import Path

# Allow running from project root without installing the package
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.class_mapping import EXCLUDED_CLASSES, PLANTDOC_TO_PLANTVILLAGE

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def _collect_images(class_dir: Path) -> list[Path]:
    """Return sorted list of image paths in a class directory."""
    return sorted(
        p for p in class_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES
    )


def _copy_sample(
    src_class_dir: Path,
    dst_class_dir: Path,
    n: int,
    rng: random.Random,
) -> int:
    """Copy up to n randomly sampled images from src → dst. Returns copy count."""
    images = _collect_images(src_class_dir)
    if not images:
        print(f"  [WARN] No images found in {src_class_dir}")
        return 0
    sample = rng.sample(images, min(n, len(images)))
    dst_class_dir.mkdir(parents=True, exist_ok=True)
    for img in sample:
        shutil.copy2(img, dst_class_dir / img.name)
    return len(sample)


def create_plantvillage_subset(
    pv_root: Path,
    subset_root: Path,
    per_class: int,
    rng: random.Random,
) -> dict[str, int]:
    """
    Copy per_class images per class from PlantVillage to subset.

    Returns:
        Dict mapping class_name → images copied.
    """
    print(f"\nPlantVillage → {subset_root / 'plantvillage'}")
    class_counts: dict[str, int] = {}
    for class_dir in sorted(pv_root.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        if class_name in EXCLUDED_CLASSES:
            print(f"  Skipping excluded: {class_name}")
            continue
        dst = subset_root / "plantvillage" / class_name
        n = _copy_sample(class_dir, dst, per_class, rng)
        class_counts[class_name] = n
        print(f"  {class_name}: {n} images")
    return class_counts


def create_plantdoc_subset(
    pd_root: Path,
    subset_root: Path,
    per_class: int,
    rng: random.Random,
) -> dict[str, dict[str, int]]:
    """
    Copy per_class images per class for both PlantDoc train and test splits.

    Returns:
        {'train': {class: count}, 'test': {class: count}}
    """
    split_counts: dict[str, dict[str, int]] = {"train": {}, "test": {}}
    for split in ("train", "test"):
        split_dir = pd_root / split
        if not split_dir.exists():
            print(f"  [WARN] PlantDoc split dir not found: {split_dir}")
            continue
        print(f"\nPlantDoc/{split} → {subset_root / 'plantdoc' / split}")
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            if class_name not in PLANTDOC_TO_PLANTVILLAGE:
                print(f"  [WARN] Unknown PlantDoc class '{class_name}' — skipping")
                continue
            dst = subset_root / "plantdoc" / split / class_name
            n = _copy_sample(class_dir, dst, per_class, rng)
            split_counts[split][class_name] = n
            print(f"  {class_name}: {n} images")
    return split_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a small sample subset from PlantVillage and PlantDoc datasets."
    )
    parser.add_argument(
        "--pv_root",
        type=Path,
        default=Path("data/plantvillage dataset/color"),
        help="PlantVillage color root directory.",
    )
    parser.add_argument(
        "--pd_root",
        type=Path,
        default=Path("data/platdoc dataset"),
        help="PlantDoc dataset root (must contain train/ and test/).",
    )
    parser.add_argument(
        "--subset_root",
        type=Path,
        default=Path("data/sample_subset"),
        help="Output directory for the sample subset.",
    )
    parser.add_argument(
        "--per_class_pv",
        type=int,
        default=10,
        help="Images per PlantVillage class.",
    )
    parser.add_argument(
        "--per_class_pd",
        type=int,
        default=5,
        help="Images per PlantDoc class per split.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    if not args.pv_root.exists():
        print(f"[ERROR] PlantVillage root not found: {args.pv_root}")
        sys.exit(1)
    if not args.pd_root.exists():
        print(f"[ERROR] PlantDoc root not found: {args.pd_root}")
        sys.exit(1)

    args.subset_root.mkdir(parents=True, exist_ok=True)

    pv_counts = create_plantvillage_subset(
        args.pv_root, args.subset_root, args.per_class_pv, rng
    )
    pd_counts = create_plantdoc_subset(
        args.pd_root, args.subset_root, args.per_class_pd, rng
    )

    total_pv = sum(pv_counts.values())
    total_pd = sum(sum(split.values()) for split in pd_counts.values())
    total = total_pv + total_pd

    metadata = {
        "seed": args.seed,
        "per_class_pv": args.per_class_pv,
        "per_class_pd": args.per_class_pd,
        "plantvillage_classes": len(pv_counts),
        "plantvillage_images": total_pv,
        "plantdoc_train_classes": len(pd_counts.get("train", {})),
        "plantdoc_test_classes": len(pd_counts.get("test", {})),
        "plantdoc_images": total_pd,
        "total_images": total,
        "generated_at": datetime.now().isoformat(),
    }

    meta_path = args.subset_root / "metadata.json"
    with meta_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    # Calculate approximate disk size
    total_bytes = sum(
        p.stat().st_size
        for p in args.subset_root.rglob("*")
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
    )
    size_mb = total_bytes / 1_000_000

    print(f"\n{'─' * 60}")
    print(f"Sample subset created at: {args.subset_root}")
    print(f"  PlantVillage classes : {len(pv_counts)}")
    print(f"  PlantVillage images  : {total_pv}")
    print(f"  PlantDoc images      : {total_pd}")
    print(f"  Total images         : {total}")
    print(f"  Disk size            : {size_mb:.1f} MB")
    print(f"  Metadata saved       : {meta_path}")
    print(f"{'─' * 60}")


if __name__ == "__main__":
    main()
