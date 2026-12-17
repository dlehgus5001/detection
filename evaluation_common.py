"""Evaluate a detector checkpoint and save separate ground-truth and prediction images."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import box_iou

from convert_yolo_to_coco import SPLITS, read_yolo_split
from detection_common import detection_records, positive_thread_count, select_device


COLORS = {"gt": "#4cc9f0", "tp": "#36d67a", "fp": "#ff5465"}


def yolo_class_ids(classes):
    # YOLO training can compact sparse source IDs into consecutive detector IDs.
    result = []
    for category, name in classes:
        suffix = name.removeprefix("class_")
        result.append(int(suffix) if name.startswith("class_") and suffix.isdecimal() else category)
    if len(set(result)) != len(result):
        raise ValueError("Checkpoint classes do not map to distinct YOLO class IDs")
    return result


def match_predictions(predictions, ground_truth, threshold):
    predictions.sort(key=lambda row: row["score"], reverse=True)
    predicted_boxes = torch.tensor([row["box"] for row in predictions], dtype=torch.float32).reshape(-1, 4)
    target_boxes = torch.tensor([row["box"] for row in ground_truth], dtype=torch.float32).reshape(-1, 4)
    target_labels = torch.tensor([row["class_id"] for row in ground_truth], dtype=torch.long)
    overlaps = box_iou(predicted_boxes, target_boxes)
    matched = torch.zeros(len(ground_truth), dtype=torch.bool)
    counts = {"tp": 0, "fp": 0, "fn": 0}
    for index, prediction in enumerate(predictions):
        same_class = target_labels == prediction["class_id"]
        eligible = same_class & ~matched & (overlaps[index] >= threshold)
        if eligible.any():
            gt_index = overlaps[index].masked_fill(~eligible, -1).argmax().item()
            matched[gt_index] = True
            prediction.update(status="tp", ground_truth_index=gt_index, iou=overlaps[index, gt_index].item())
        else:
            prediction["status"] = "fp"
        counts[prediction["status"]] += 1

    for target, is_matched in zip(ground_truth, matched.tolist()):
        target["status"] = "gt" if is_matched else "fn"
        counts["fn"] += int(not is_matched)
    return counts


def draw_label(draw, text, anchor, image_size, color, font, *, below=None):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    padding = 3
    width, height = right - left + 2 * padding, bottom - top + 2 * padding
    x, y = anchor
    if below is not None:
        y = y - height if y >= height else below
    x = max(0, min(x, image_size[0] - width))
    y = max(0, min(y, image_size[1] - height))
    draw.rectangle((x, y, x + width, y + height), fill=color)
    draw.text((x + padding - left, y + padding - top), text, fill="#101820", font=font)


def draw_annotations(image, records, summary, *, prediction_view):
    draw = ImageDraw.Draw(image)
    font_size = max(12, min(32, min(image.size) // 32))
    font = ImageFont.load_default(size=font_size)
    width = max(2, font_size // 7)
    marker_radius = max(12, max(image.size) // 80)
    draw_label(draw, summary, (4, 4), image.size, "#edf2f7", font)
    for record in records:
        x1, y1, x2, y2 = (round(value) for value in record["box"])
        label_top, label_bottom = y1, y2 + 1
        if prediction_view:
            status = record["status"]
            color = COLORS[status]
            caption = f"{status.upper()} {record['label']} {record['score']:.1%}"
        else:
            color = COLORS["gt"]
            caption = f"GT {record['label']}"
            if max(x2 - x1, y2 - y1) <= marker_radius:
                # A circle locates a tiny annotation while the rectangle retains its coordinates.
                center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
                marker = (
                    center_x - marker_radius, center_y - marker_radius,
                    center_x + marker_radius, center_y + marker_radius,
                )
                draw.ellipse(marker, outline="#101820", width=width + 2)
                draw.ellipse(marker, outline=color, width=width)
                label_top, label_bottom = marker[1], marker[3] + 1
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        draw_label(draw, caption, (x1, label_top), image.size, color, font, below=label_bottom)


def evaluate(args, architecture, load_adapter):
    images, annotations, missing = read_yolo_split(args.data, args.split, clip_labels=args.clip_labels)
    if not images:
        raise ValueError(f"No images in {args.data / 'images' / args.split}")
    if missing == len(images):
        raise ValueError(f"No matching label files in {args.data / 'labels' / args.split}")

    device = select_device(args.device)
    detector, classes = load_adapter(args.model, device, args.threads)
    source_ids = yolo_class_ids(classes)
    index_to_name = {index: name for index, (_, name) in enumerate(classes)}
    names = {class_id: name for class_id, (_, name) in zip(source_ids, classes)}

    targets = defaultdict(list)
    for row in annotations:
        class_id = row["category_id"]
        x, y, w, h = row["bbox"]
        targets[row["image_id"]].append({
            "class_id": class_id, "label": names.get(class_id, f"class_{class_id}"),
            "box": [x, y, x + w, y + h],
        })

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    totals = {"tp": 0, "fp": 0, "fn": 0}
    predict_args = {"threshold": args.threshold}
    if args.nms_threshold is not None:
        predict_args["nms_threshold"] = args.nms_threshold

    print(f"Evaluating {architecture} on {len(images)} images from {args.split} on {device}", flush=True)
    with (output / "results.jsonl").open("x", encoding="utf-8") as results_file, torch.inference_mode():
        for index, row in enumerate(images, 1):
            relative = Path(row["file_name"])
            with Image.open(args.data / "images" / args.split / relative) as source:
                image = source.convert("RGB")
            raw = detector.predict([image], **predict_args)[0]
            predictions = detection_records(raw, index_to_name)
            for prediction in predictions:
                prediction["class_id"] = source_ids[prediction["label_id"]]
            ground_truth = targets[row["id"]]
            counts = match_predictions(predictions, ground_truth, args.iou_threshold)
            for name, count in counts.items():
                totals[name] += count

            image_name = relative.with_suffix(".jpg")
            ground_truth_image = Path("images/ground_truth") / image_name
            prediction_image = Path("images/predictions") / image_name
            prediction_summary = f"Pred {len(predictions)}   TP {counts['tp']}   FP {counts['fp']}"
            views = (
                (ground_truth_image, ground_truth, f"GT {len(ground_truth)}", False),
                (prediction_image, predictions, prediction_summary, True),
            )
            for view, records, summary, prediction_view in views:
                destination = output / view
                destination.parent.mkdir(parents=True, exist_ok=True)
                annotated = image.copy()
                draw_annotations(annotated, records, summary, prediction_view=prediction_view)
                annotated.save(destination, quality=93)

            result = {
                "image": relative.as_posix(), "annotated_image": prediction_image.as_posix(),
                "ground_truth_image": ground_truth_image.as_posix(),
                "label_exists": (args.data / "labels" / args.split / relative.with_suffix(".txt")).is_file(),
                **counts, "predictions": predictions, "ground_truth": ground_truth,
            }
            results_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            if index == 1 or index % 25 == 0 or index == len(images):
                print(f"Evaluated {index}/{len(images)} images", flush=True)

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    summary = {
        "architecture": architecture, "split": args.split, "images": len(images), "missing_label_files": missing,
        "score_threshold": args.threshold, "iou_threshold": args.iou_threshold,
        "nms_threshold": args.nms_threshold, **totals,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main(architecture, load_adapter, *, nms_threshold=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help=f"Trained {architecture} last.pth")
    parser.add_argument("--data", required=True, type=Path, help="Dataset root containing images/ and labels/")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=positive_thread_count)
    parser.add_argument("--threshold", type=float, default=0.3, help="Minimum detection score")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Minimum IoU for a correct detection")
    if nms_threshold is None:
        parser.set_defaults(nms_threshold=None)
    else:
        parser.add_argument("--nms-threshold", type=float, default=nms_threshold)
    parser.add_argument("--clip-labels", action="store_true", help="Clip YOLO boxes at image boundaries")
    args = parser.parse_args()
    if not args.model.is_file() or args.model.suffix.lower() != ".pth":
        parser.error(f"--model must be a local {architecture} .pth checkpoint")
    if not 0 <= args.threshold <= 1 or not 0 < args.iou_threshold <= 1:
        parser.error("score threshold must be in [0, 1], and IoU must be in (0, 1]")
    if args.nms_threshold is not None and not 0 <= args.nms_threshold <= 1:
        parser.error("NMS threshold must be in [0, 1]")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("--output-dir must be a new or empty directory")
    try:
        evaluate(args, architecture, load_adapter)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
