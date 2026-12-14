import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_common import detection_records, open_onnx_session, run_transformers


def run_checkpoint(*args, **kwargs):
    from backend import build
    from training_common import infer_checkpoint

    return infer_checkpoint("detr", build, *args, **kwargs)


def run_onnx(path, image, device, threshold, threads=None):
    from transformers import DetrImageProcessor

    session = open_onnx_session(path, device, threads)
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].name != "input" or len(inputs[0].shape) != 4:
        raise SystemExit("Expected a DETR ONNX export with one input named 'input'.")
    metadata = session.get_modelmeta().custom_metadata_map
    stride = max(1, int(metadata.get("stride", 1)))
    height, width = (
        dimension if isinstance(dimension, int) else (size + stride - 1) // stride * stride
        for dimension, size in zip(inputs[0].shape[-2:], (image.height, image.width))
    )
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    logits, boxes = session.run(["logits", "boxes"], {"input": np.ascontiguousarray(pixels)})
    output = SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    detections = DetrImageProcessor().post_process_object_detection(
        output, threshold=threshold, target_sizes=[(image.height, image.width)]
    )[0]
    labels = ast.literal_eval(metadata.get("names", "{}"))
    return detection_records(detections, labels)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import DetrForObjectDetection, DetrImageProcessor

    run_transformers(
        DetrForObjectDetection, DetrImageProcessor,
        onnx_model=Path(__file__).with_name("weights") / "detr.onnx",
        onnx_runner=run_onnx,
        checkpoint_runner=run_checkpoint,
    )
