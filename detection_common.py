import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image


def positive_thread_count(value):
    threads = int(value)
    if threads < 1:
        raise argparse.ArgumentTypeError("thread count must be greater than zero")
    return threads


def inference_parser(default_model=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=default_model is None, default=default_model, type=Path,
        help="Local model path",
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument(
        "--threads", type=positive_thread_count,
        help="CPU threads for ONNX or PyTorch checkpoint inference",
    )
    return parser


def select_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but no usable CUDA device is available.")
    return requested


def open_onnx_session(path, device, threads=None):
    import onnxruntime as ort

    if threads is None:
        try:
            available_cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            available_cpus = os.cpu_count() or 1
        threads = min(4, max(1, available_cpus))
    options = ort.SessionOptions()
    # An explicit thread count avoids ONNX Runtime's automatic CPU affinity.
    options.intra_op_num_threads = threads

    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if device == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
        raise SystemExit("ONNX Runtime could not initialize CUDAExecutionProvider.")
    return session


def run_detr_onnx(path, image, device, threshold, threads=None):
    import numpy as np

    session = open_onnx_session(path, device, threads)
    inputs = {item.name: item.shape for item in session.get_inputs()}
    shape = inputs.get("images", [])
    if set(inputs) != {"images", "orig_target_sizes"} or len(shape) != 4:
        raise SystemExit("Expected a detector ONNX export with images and orig_target_sizes inputs.")
    height, width = shape[-2:]
    if not all(isinstance(value, int) and value > 0 for value in (height, width)):
        raise SystemExit("The detector ONNX export must have fixed image height and width.")
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    labels, boxes, scores = session.run(
        ["labels", "boxes", "scores"],
        {"images": np.ascontiguousarray(batch), "orig_target_sizes": np.array([image.size], dtype=np.int64)},
    )
    return [
        {"label_id": int(label), "label": str(label), "score": float(score), "box": box.tolist()}
        for label, box, score in zip(labels[0], boxes[0], scores[0])
        if score >= threshold
    ]


def detection_records(detections, labels):
    return [
        {"label_id": label, "label": labels.get(label, str(label)), "score": score, "box": box}
        for score, label, box in zip(
            detections["scores"].tolist(),
            detections["labels"].tolist(),
            detections["boxes"].tolist(),
        )
    ]


def run_transformers(
    model_class, processor_class, onnx_model=None, onnx_runner=run_detr_onnx, checkpoint_runner=None
):
    parser = inference_parser(onnx_model)
    args = parser.parse_args()
    use_onnx = onnx_model is not None and args.model.is_file() and args.model.suffix.lower() == ".onnx"
    use_checkpoint = checkpoint_runner is not None and args.model.is_file() and args.model.suffix.lower() == ".pth"
    if not (use_onnx or use_checkpoint or args.model.is_dir()):
        formats = ["Hugging Face model directory"]
        if onnx_model is not None:
            formats.append("ONNX file")
        if checkpoint_runner is not None:
            formats.append("PyTorch .pth checkpoint")
        parser.error(f"--model must be a local {' or '.join(formats)}")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    device = select_device(args.device)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    if use_onnx:
        detections = onnx_runner(args.model, image, device, args.threshold, threads=args.threads)
        print(json.dumps(detections, ensure_ascii=False))
        return
    if use_checkpoint:
        detections = checkpoint_runner(args.model, image, device, args.threshold, threads=args.threads)
        print(json.dumps(detections, ensure_ascii=False))
        return

    processor = processor_class.from_pretrained(args.model, local_files_only=True)
    model = model_class.from_pretrained(
        args.model, local_files_only=True, use_pretrained_backbone=False
    ).to(device).eval()
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model(**inputs)
        detections = processor.post_process_object_detection(
            output, threshold=args.threshold, target_sizes=[(image.height, image.width)]
        )[0]

    records = detection_records(detections, model.config.id2label)
    print(json.dumps(records, ensure_ascii=False))
