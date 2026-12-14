"""Train D-FINE Nano on a local COCO or YOLO dataset."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import yaml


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


def memory_annotations(document):
    if not hasattr(os, "memfd_create"):
        raise ValueError("Direct YOLO input requires Linux memory-backed file support")
    descriptor = os.memfd_create("dfine-annotations")
    with open(descriptor, "w", encoding="utf-8", closefd=False) as handle:
        json.dump(document, handle, ensure_ascii=False)
    os.lseek(descriptor, 0, os.SEEK_SET)
    os.set_inheritable(descriptor, True)
    return Path(f"/proc/self/fd/{descriptor}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Root of the training dataset")
    parser.add_argument("--data-format", choices=("coco", "yolo"), default="coco")
    parser.add_argument("--clip-labels", action="store_true", help="Clip normalized YOLO annotations at image boundaries")
    parser.add_argument("--output-dir", required=True, type=Path, help="Training checkpoint directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=72, help="Total epochs, including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training and validation batch size")
    parser.add_argument("--size", type=int, help="Square training input size (default: 512, or the resume checkpoint size)")
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=2, help="Data loader workers per split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-amp", action="store_true", help="Enable upstream mixed precision training")
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument("--weights", type=Path, help="Local detector checkpoint in place of the ImageNet backbone")
    checkpoint_args.add_argument("--resume", type=Path, help="Continue from a training checkpoint")
    args = parser.parse_args()

    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers must be nonnegative")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.size is not None and (args.size < 256 or args.size % 32):
        parser.error("--size must be a multiple of 32 and at least 256")
    if not math.isfinite(args.lr) or not math.isfinite(args.weight_decay) or args.lr <= 0 or args.weight_decay < 0:
        parser.error("--lr must be positive and --weight-decay must be nonnegative")
    if args.clip_labels and args.data_format != "yolo":
        parser.error("--clip-labels requires --data-format yolo")

    model_dir = Path(__file__).resolve().parent
    upstream = model_dir / "upstream"
    config = upstream / "configs/dfine/custom/dfine_hgnetv2_n_custom.yml"
    checkpoint = args.resume or args.weights
    backbone = model_dir / "weights/PPHGNetV2_B0_stage1.pth"
    if not (checkpoint or backbone).is_file():
        parser.error(f"Missing PyTorch checkpoint: {checkpoint or backbone}")

    dataset = args.data.resolve()
    documents = None
    try:
        if args.data_format == "yolo":
            sys.path.insert(0, str(model_dir.parent))
            from convert_yolo_to_coco import load_yolo_dataset

            documents, _ = load_yolo_dataset(dataset, ("train", "val"), clip_labels=args.clip_labels)
            train_dir, val_dir = dataset / "images/train", dataset / "images/val"
            train_size, val_size = (len(documents[split]["images"]) for split in ("train", "val"))
            categories = [(row["id"], row["name"]) for row in documents["train"]["categories"]]
        else:
            train_dir, train_json, train_categories, train_size = read_split(dataset, "train2017")
            val_dir, val_json, val_categories, val_size = read_split(dataset, "val2017")
            if train_categories != val_categories:
                raise ValueError("Training and validation categories must match")
            categories = train_categories
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read {args.data_format.upper()} dataset: {exc}")
    if train_size == 0 or val_size == 0:
        parser.error("Need at least one training image and one validation image")

    output = args.output_dir.resolve()
    if output.exists() and not output.is_dir():
        parser.error(f"Output path is not a directory: {output}")
    if args.resume is None and output.is_dir() and any(output.iterdir()):
        parser.error("Use an empty output directory for a new run or pass --resume")

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the active PyTorch environment")

    size = args.size or 512
    if args.resume:
        from backend import checkpoint_state, checkpoint_size

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if args.epochs <= state["last_epoch"] + 1:
            parser.error("--epochs must exceed the epoch in --resume")
        if "class_names" in state and state["class_names"] != [name for _, name in categories]:
            parser.error("Training categories differ from --resume")
        size = checkpoint_size(checkpoint_state(state))
        if args.size is not None and args.size != size:
            parser.error(f"--resume requires the original training size ({size})")

    if documents is not None:
        try:
            train_json, val_json = (memory_annotations(documents[split]) for split in ("train", "val"))
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot create memory-backed annotations: {exc}")

    dataloader = upstream / "configs/dfine/include/dataloader.yml"
    data_config = yaml.safe_load(dataloader.read_text(encoding="utf-8"))
    overrides = [
        f"num_classes={len(categories)}",
        f"class_names={json.dumps([name for _, name in categories])}",
        "remap_mscoco_category=False",
        f"eval_spatial_size=[{size}, {size}]",
        f"epochs={args.epochs}",
        f"optimizer.lr={args.lr}",
        f"optimizer.weight_decay={args.weight_decay}",
        "lr_warmup_scheduler.warmup_duration=0",
        "num_visualization_sample_batch=0",
        "train_dataloader.drop_last=False",
        f"train_dataloader.collate_fn.base_size={size}",
        f"train_dataloader.collate_fn.stop_epoch={args.epochs}",
        f"train_dataloader.dataset.transforms.policy.epoch={args.epochs}",
        f"train_dataloader.total_batch_size={args.batch_size}",
        f"val_dataloader.total_batch_size={args.batch_size}",
        f"train_dataloader.num_workers={args.workers}",
        f"val_dataloader.num_workers={args.workers}",
        f"train_dataloader.dataset.img_folder={json.dumps(str(train_dir))}",
        f"train_dataloader.dataset.ann_file={json.dumps(str(train_json))}",
        f"val_dataloader.dataset.img_folder={json.dumps(str(val_dir))}",
        f"val_dataloader.dataset.ann_file={json.dumps(str(val_json))}",
    ]
    for split in ("train", "val"):
        name = f"{split}_dataloader"
        ops = data_config[name]["dataset"]["transforms"]["ops"]
        for op in ops:
            if op["type"] == "Resize":
                op["size"] = [size, size]
        overrides.append(f"{name}.dataset.transforms.ops={json.dumps(ops)}")
    config_data = yaml.safe_load(config.read_text(encoding="utf-8"))
    groups = config_data["optimizer"]["params"]
    for group in groups:
        group.update(lr=args.lr, weight_decay=args.weight_decay)
    overrides.append(f"optimizer.params={json.dumps(groups)}")

    command = [
        sys.executable, str(upstream / "train.py"), "-c", str(config),
        "--device", args.device, "--seed", str(args.seed), "--output-dir", str(output),
    ]
    if checkpoint is None:
        overrides.append(f"HGNetv2.pretrained_path={json.dumps(str(backbone))}")
    else:
        command.extend(["-r" if args.resume is not None else "-t", str(checkpoint.resolve())])
    if args.use_amp and args.device == "cuda":
        command.append("--use-amp")
    os.chdir(upstream)
    os.execv(sys.executable, [*command, "-u", *overrides])


if __name__ == "__main__":
    main()
