import argparse
import json
from pathlib import Path

import torch
from PIL import Image


def inference_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path, help="Local model path")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, default=0.3)
    return parser


def select_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no usable CUDA device is available.")
    return requested


def run_transformers(model_class, processor_class):
    parser = inference_parser()
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("--model must be a local directory")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    device = select_device(args.device)
    processor = processor_class.from_pretrained(args.model, local_files_only=True)
    model = model_class.from_pretrained(
        args.model, local_files_only=True, use_pretrained_backbone=False
    ).to(device).eval()
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model(**inputs)
        detections = processor.post_process_object_detection(
            output, threshold=args.threshold, target_sizes=[(image.height, image.width)]
        )[0]

    records = []
    for score, label, box in zip(
        detections["scores"].tolist(),
        detections["labels"].tolist(),
        detections["boxes"].tolist(),
    ):
        records.append({
            "label_id": label,
            "label": model.config.id2label.get(label, str(label)),
            "score": score,
            "box": box,
        })
    print(json.dumps(records, ensure_ascii=False))
