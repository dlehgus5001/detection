"""Fine-tune the bundled D-FINE Nano model on a local COCO dataset."""

import argparse
import json
import os
import sys
from pathlib import Path


def read_split(root, split):
    image_dir = root / split
    annotation_path = root / "annotations" / f"instances_{split}.json"
    if not image_dir.is_dir():
        raise ValueError(f"Missing image directory: {image_dir}")
    document = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = sorted((category["id"], category["name"]) for category in document["categories"])
    category_ids = [category_id for category_id, _ in categories]
    if not categories or category_ids != list(range(len(categories))):
        raise ValueError(f"Expected consecutive category IDs starting at zero in {annotation_path}")
    return image_dir, annotation_path, categories, len(document["images"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Converted COCO dataset directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Training checkpoint directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, help="Total epochs (default: upstream Nano schedule)")
    parser.add_argument("--batch-size", type=int, default=2, help="Training and validation batch size")
    parser.add_argument("--workers", type=int, default=2, help="Data loader workers per split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-amp", action="store_true", help="Enable upstream mixed precision training")
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument("--weights", type=Path, help="Fine-tuning checkpoint (default: bundled COCO weights)")
    checkpoint_args.add_argument("--resume", type=Path, help="Continue from a training checkpoint")
    args = parser.parse_args()

    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers must be nonnegative")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")

    model_dir = Path(__file__).resolve().parent
    upstream = model_dir / "upstream"
    config = upstream / "configs/dfine/custom/dfine_hgnetv2_n_custom.yml"
    checkpoint = (args.resume or args.weights or model_dir / "weights/dfine_n_coco.pth").resolve()
    if not checkpoint.is_file():
        parser.error(f"Missing PyTorch checkpoint: {checkpoint}")

    dataset = args.data.resolve()
    try:
        train_dir, train_json, train_categories, train_size = read_split(dataset, "train2017")
        val_dir, val_json, val_categories, val_size = read_split(dataset, "val2017")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read COCO dataset: {exc}")
    if train_categories != val_categories:
        parser.error("Training and validation categories must match")
    if train_size < args.batch_size or val_size == 0:
        parser.error("Need at least one training batch and one validation image")

    output = args.output_dir.resolve()
    if output.exists() and not output.is_dir():
        parser.error(f"Output path is not a directory: {output}")
    if args.resume is None and output.is_dir() and any(output.iterdir()):
        parser.error("Use an empty output directory for a new run or pass --resume")

    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in the active PyTorch environment")

    overrides = [
        f"num_classes={len(train_categories)}",
        "remap_mscoco_category=False",
        f"train_dataloader.total_batch_size={args.batch_size}",
        f"val_dataloader.total_batch_size={args.batch_size}",
        f"train_dataloader.num_workers={args.workers}",
        f"val_dataloader.num_workers={args.workers}",
        f"train_dataloader.dataset.img_folder={json.dumps(str(train_dir))}",
        f"train_dataloader.dataset.ann_file={json.dumps(str(train_json))}",
        f"val_dataloader.dataset.img_folder={json.dumps(str(val_dir))}",
        f"val_dataloader.dataset.ann_file={json.dumps(str(val_json))}",
    ]
    if args.epochs is not None:
        overrides.append(f"epochs={args.epochs}")

    command = [
        sys.executable, str(upstream / "train.py"), "-c", str(config),
        "--device", args.device, "--seed", str(args.seed), "--output-dir", str(output),
        "-r" if args.resume is not None else "-t", str(checkpoint),
    ]
    if args.use_amp:
        command.append("--use-amp")
    os.chdir(upstream)
    os.execv(sys.executable, [*command, "-u", *overrides])


if __name__ == "__main__":
    main()
