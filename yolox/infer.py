import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_common import inference_parser, open_onnx_session, select_device


def preprocess(image, height, width):
    original_height, original_width = image.shape[:2]
    scale = min(height / original_height, width / original_width)
    resized = cv2.resize(
        image, (max(1, int(original_width * scale)), max(1, int(original_height * scale)))
    )
    padded = np.full((height, width, 3), 114, dtype=np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), scale


def decode(output, height, width, p6):
    strides = (8, 16, 32, 64) if p6 else (8, 16, 32)
    grids, scales = [], []
    for stride in strides:
        y, x = np.indices((height // stride, width // stride))
        grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
        scales.append(np.full((x.size, 1), stride))
    grid, scale = np.concatenate(grids), np.concatenate(scales)
    if len(output) != len(grid):
        raise SystemExit("YOLOX output size differs from the grid. Check --p6 and --decoded.")
    output = output.copy()
    output[:, :2] = (output[:, :2] + grid) * scale
    output[:, 2:4] = np.exp(output[:, 2:4]) * scale
    return output


def postprocess(output, scale, threshold, nms_threshold, image_shape):
    labels = output[:, 5:].argmax(axis=1)
    scores = output[:, 4] * output[np.arange(len(output)), labels + 5]
    keep = scores >= threshold
    centers, sizes = output[keep, :2] / scale, output[keep, 2:4] / scale
    labels, scores = labels[keep], scores[keep]
    corners = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=1)
    xywh = np.concatenate((corners[:, :2], sizes), axis=1)
    records = []
    height, width = image_shape[:2]
    for label in np.unique(labels):
        candidates = np.flatnonzero(labels == label)
        indices = cv2.dnn.NMSBoxes(
            xywh[candidates].tolist(), scores[candidates].tolist(), 0.0, nms_threshold
        )
        for index in np.asarray(indices, dtype=int).reshape(-1):
            row = candidates[index]
            box = np.clip(corners[row], 0, [width, height, width, height])
            records.append({"label_id": int(label), "score": float(scores[row]), "box": box.tolist()})
    return sorted(records, key=lambda item: item["score"], reverse=True)


def main():
    parser = inference_parser(Path(__file__).with_name("weights") / "yolox_s.onnx")
    parser.add_argument("--size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"), default=(640, 640))
    parser.add_argument("--nms-threshold", type=float, default=0.45)
    parser.add_argument("--decoded", action="store_true", help="Export used --decode_in_inference")
    parser.add_argument("--p6", action="store_true", help="Raw output includes stride 64")
    args = parser.parse_args()
    if not args.model.is_file() or args.model.suffix.lower() not in (".onnx", ".pth"):
        parser.error("--model must be a local YOLOX ONNX file or PyTorch .pth checkpoint")
    if not 0 <= args.threshold <= 1 or not 0 <= args.nms_threshold <= 1:
        parser.error("thresholds must be between 0 and 1")
    device = select_device(args.device)
    if args.model.suffix.lower() == ".pth":
        from PIL import Image
        from backend import build
        from training_common import infer_checkpoint

        with Image.open(args.image) as source:
            image = source.convert("RGB")
        records = infer_checkpoint(
            "yolox", build, args.model, image, device, args.threshold, threads=args.threads,
            nms_threshold=args.nms_threshold,
        )
        print(json.dumps(records, ensure_ascii=False))
        return
    session = open_onnx_session(args.model, device, args.threads)
    model_input = session.get_inputs()[0]
    height, width = [
        dimension if isinstance(dimension, int) else fallback
        for dimension, fallback in zip(model_input.shape[-2:], args.size)
    ]
    if height <= 0 or width <= 0:
        parser.error("input dimensions must be positive")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"could not read image: {args.image}")
    batch, scale = preprocess(image, height, width)
    if model_input.type == "tensor(float16)":
        batch = batch.astype(np.float16)
    output = session.run(None, {model_input.name: batch})[0]
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] < 6:
        raise SystemExit("Expected YOLOX output shaped [1, candidates, 5 + classes].")
    predictions = output[0].astype(np.float32)
    if not args.decoded:
        predictions = decode(predictions, height, width, args.p6)
    print(json.dumps(postprocess(predictions, scale, args.threshold, args.nms_threshold, image.shape)))


if __name__ == "__main__":
    main()
