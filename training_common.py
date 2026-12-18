"""Local training and checkpoint inference for the PyTorch detector entry points."""

import argparse
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_convert

from convert_yolo_to_coco import load_yolo_dataset
from detection_common import select_device
from training_config import parse_training_args


class DetectionDataset(Dataset):
    def __init__(self, root, document, category_ids):
        self.root = root
        self.images = document["images"]
        if not self.images:
            raise ValueError(f"No images in {root}")
        self.annotations = defaultdict(list)
        for annotation in document["annotations"]:
            if not annotation.get("iscrowd", 0):
                self.annotations[annotation["image_id"]].append(annotation)
        self.category_indices = {key: index for index, key in enumerate(category_ids)}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        item = self.images[index]
        with Image.open(self.root / item["file_name"]) as original:
            image = original.convert("RGB")
        annotations = self.annotations[item["id"]]
        boxes = torch.tensor([obj["bbox"] for obj in annotations], dtype=torch.float32).reshape(-1, 4)
        width, height = image.size
        boxes = box_convert(boxes, "xywh", "xyxy")
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        keep = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes = box_convert(boxes[keep], "xyxy", "cxcywh") / torch.tensor([width, height, width, height])
        labels = torch.tensor([self.category_indices[obj["category_id"]] for obj in annotations], dtype=torch.long)
        return image, {"image_id": item["id"], "boxes": boxes, "labels": labels[keep]}


def collate(batch):
    return tuple(zip(*batch))


def prepare_datasets(args):
    if args.data_format == "yolo":
        documents, _ = load_yolo_dataset(args.data, ("train", "val"), clip_labels=args.clip_labels)
        roots = {split: args.data / "images" / split for split in documents}
    else:
        documents, roots = {}, {}
        for split in ("train", "val"):
            split_name = f"{split}2017"
            annotation = args.data / "annotations" / f"instances_{split_name}.json"
            documents[split] = json.loads(annotation.read_text(encoding="utf-8"))
            roots[split] = args.data / split_name
            if not roots[split].is_dir():
                raise ValueError(f"Missing image directory: {roots[split]}")

    def categories(document):
        return dict(sorted((row["id"], row["name"]) for row in document["categories"]))

    category_names = categories(documents["train"])
    if not category_names or category_names != categories(documents["val"]):
        raise ValueError("Training and validation categories must match and contain at least one class")
    for split, document in documents.items():
        invalid = {obj["category_id"] for obj in document["annotations"]} - category_names.keys()
        if invalid:
            raise ValueError(f"Unknown category IDs in {split}: {sorted(invalid)}")
    if not any(not obj.get("iscrowd", 0) for obj in documents["train"]["annotations"]):
        raise ValueError("The training split has no annotated objects")

    datasets = {split: DetectionDataset(roots[split], document, category_names) for split, document in documents.items()}
    return datasets, documents["val"], category_names


def resize_batch(images, size, device, *, imagenet=False):
    array = np.stack([np.asarray(image.resize((size, size), Image.Resampling.BILINEAR)) for image in images])
    batch = torch.from_numpy(array).to(device).permute(0, 3, 1, 2).float().div_(255)
    if imagenet:
        mean = batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        batch = (batch - mean) / std
    return batch


def model_targets(targets, device, label_key="labels"):
    return [{"boxes": obj["boxes"].to(device), label_key: obj["labels"].to(device)} for obj in targets]


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_detector_weights(model, state, allowed_mismatch):
    compatible = {}
    current = model.state_dict()
    for key, tensor in current.items():
        if key in state and tensor.shape == state[key].shape:
            compatible[key] = state[key]
        elif key not in state and key.endswith(".num_batches_tracked"):
            # Official weights converted from Paddle omit PyTorch's batch counter.
            continue
        elif not any(part in key for part in allowed_mismatch):
            raise ValueError(f"Checkpoint is missing a compatible tensor for {key}")
    model.load_state_dict(compatible, strict=False)


def backbone_weights(module, path):
    state = load_checkpoint(path)
    # ImageNet classifiers include an unused classification head.
    module.load_state_dict({key: state[key] for key in module.state_dict() if key in state}, strict=True)


def evaluate(adapter, batches, coco, category_ids):
    from pycocotools.cocoeval import COCOeval

    adapter.model.eval()
    results = []
    with torch.inference_mode():
        for images, targets in batches:
            for image, target, predictions in zip(images, targets, adapter.predict(images, threshold=0.001)):
                scores, labels, boxes = (predictions[key].cpu() for key in ("scores", "labels", "boxes"))
                boxes[:, 0::2].clamp_(0, image.width)
                boxes[:, 1::2].clamp_(0, image.height)
                for score, label, box in zip(scores.tolist(), labels.tolist(), box_convert(boxes, "xyxy", "xywh").tolist()):
                    if box[2] > 0 and box[3] > 0:
                        results.append({
                            "image_id": target["image_id"], "category_id": category_ids[label],
                            "score": score, "bbox": box,
                        })

    if not results:
        return {"AP": 0.0, "AP50": 0.0}
    evaluator = COCOeval(coco, coco.loadRes(results), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"AP": float(evaluator.stats[0]), "AP50": float(evaluator.stats[1])}


def training_amp_dtype(architecture, device, use_amp):
    if not use_amp or device != "cuda":
        return None
    if architecture == "detr":
        # DETR's activations can overflow the narrower FP16 exponent range.
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else None
    return torch.float16


def train(architecture, build):
    from pycocotools.coco import COCO

    parser = argparse.ArgumentParser(description=f"Train {architecture} on local detection data.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--data-format", choices=("coco", "yolo"), default="coco")
    parser.add_argument("--clip-labels", action="store_true", help="Clip YOLO boxes at image boundaries")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--use-amp", action="store_true")
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument("--weights", type=Path, help="Local detector initialization checkpoint")
    checkpoint_args.add_argument("--resume", type=Path, help="Continue from last.pth")
    if architecture == "detr":
        checkpoint_args.add_argument(
            "--backbone-stride", type=int, choices=(8, 16, 32),
            help="Final feature stride for a new ImageNet-initialized DETR (16 uses DC5, default: 32)",
        )
    args = parse_training_args(parser, architecture, min_size=128)
    if args.clip_labels and args.data_format != "yolo":
        parser.error("--clip-labels requires --data-format yolo")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"Output path is not a directory: {args.output_dir}")
    if not args.resume and args.output_dir.is_dir() and any(args.output_dir.iterdir()):
        parser.error("Use an empty output directory for a new run or pass --resume")
    device = select_device(args.device)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        print(f"{architecture}: reading {args.data_format.upper()} dataset at {args.data}", flush=True)
        datasets, val_document, category_names = prepare_datasets(args)
        classes = list(category_names.items())
        initialization = args.resume or args.weights or args.backbone
        print(f"{architecture}: initializing model on {device} from {initialization}", flush=True)
        checkpoint = load_checkpoint(args.resume) if args.resume else None
        if checkpoint is not None:
            if checkpoint.get("architecture") != architecture or checkpoint["classes"] != classes:
                raise ValueError("--resume checkpoint architecture or classes differ from this run")
            if args.epochs <= checkpoint["epoch"]:
                raise ValueError("--epochs must exceed the epoch in --resume")
        size = checkpoint["size"] if checkpoint else args.size
        if args.size is not None and args.size != size:
            raise ValueError(f"--resume requires the original training size ({size})")
        config = checkpoint["config"] if checkpoint else None
        build_options = {"backbone_stride": args.backbone_stride or 32} if architecture == "detr" else {}
        adapter = build(
            len(classes), size, device, weights=args.weights, config=config, backbone_path=args.backbone,
            **build_options,
        )
        if architecture == "detr" and args.backbone is not None:
            print(f"detr: backbone_stride={build_options['backbone_stride']}", flush=True)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))

    loaders = {
        split: DataLoader(
            dataset, batch_size=args.batch_size, shuffle=(split == "train"),
            num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0,
        )
        for split, dataset in datasets.items()
    }
    coco = COCO()
    coco.dataset = dict(val_document)
    coco.dataset.setdefault("info", {})
    coco.createIndex()

    amp_dtype = training_amp_dtype(architecture, device, args.use_amp)
    precision = {None: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[amp_dtype]
    optimizer_parameters = adapter.model.parameters()
    # Older DETR checkpoints stored every parameter in a single group.
    if architecture == "detr" and (checkpoint is None or len(checkpoint["optimizer"]["param_groups"]) > 1):
        optimizer_parameters = adapter.optimizer_param_groups(args.lr)
    optimizer = torch.optim.AdamW(optimizer_parameters, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    start_epoch = 1
    if checkpoint is not None:
        adapter.model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler.is_enabled() and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{architecture}: {len(datasets['train'])} train, {len(datasets['val'])} val, {len(classes)} classes, "
        f"size={size}, batch={args.batch_size}, {args.optimizer} lr={optimizer.param_groups[0]['lr']}, "
        f"weight_decay={optimizer.param_groups[0]['weight_decay']}, precision={precision}",
        flush=True,
    )
    if architecture == "detr":
        print(
            f"detr: auxiliary_loss={adapter.config['auxiliary_loss']}, "
            f"backbone_lr={optimizer.param_groups[-1]['lr']:.6g}",
            flush=True,
        )

    train_batches, val_batches = loaders["train"], loaders["val"]
    total_batches = len(train_batches)
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_label = f"{architecture} epoch {epoch}/{args.epochs}"
        print(f"{epoch_label}: training ({total_batches} batches)", flush=True)
        adapter.model.train()
        loss_sum = 0.0
        start_time = monotonic()
        for batch, (images, targets) in enumerate(train_batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = adapter.loss(images, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            batch_loss = loss.item()
            loss_sum += batch_loss
            if batch == 1 or batch % 10 == 0 or batch == total_batches:
                print(
                    f"{epoch_label} batch {batch}/{total_batches} "
                    f"loss={batch_loss:.4f} avg_loss={loss_sum / batch:.4f} "
                    f"elapsed={monotonic() - start_time:.1f}s",
                    flush=True,
                )
        print(f"{epoch_label}: validating ({len(val_batches)} batches)", flush=True)
        metrics = evaluate(adapter, val_batches, coco, list(category_names))
        metrics.update(epoch=epoch, loss=loss_sum / total_batches)
        print(json.dumps(metrics), flush=True)
        state = {
            "architecture": architecture, "size": size, "classes": classes, "config": adapter.config,
            "epoch": epoch, "model": adapter.model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        }
        with tempfile.NamedTemporaryFile(dir=args.output_dir, prefix=".last-", suffix=".pth", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(state, temporary)
            os.replace(temporary, args.output_dir / "last.pth")
        finally:
            temporary.unlink(missing_ok=True)
        with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(metrics) + "\n")


def load_inference_adapter(architecture, build, path, device, threads=None):
    if threads is not None:
        torch.set_num_threads(threads)
    checkpoint = load_checkpoint(path)
    if checkpoint.get("architecture") != architecture:
        raise SystemExit(f"Expected a {architecture} checkpoint produced by train.py: {path}")
    classes = checkpoint["classes"]
    adapter = build(len(classes), checkpoint["size"], device, config=checkpoint["config"])
    adapter.model.load_state_dict(checkpoint["model"], strict=True)
    adapter.model.eval()
    return adapter, classes


def infer_checkpoint(architecture, build, path, image, device, threshold, threads=None, **predict_args):
    from detection_common import detection_records

    adapter, classes = load_inference_adapter(architecture, build, path, device, threads)
    with torch.inference_mode():
        predictions = adapter.predict([image], threshold=threshold, **predict_args)[0]
    return detection_records(predictions, {index: name for index, (_, name) in enumerate(classes)})
