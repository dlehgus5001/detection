import math
import sys
from pathlib import Path

import torch

from detection_common import detection_records
from training_common import load_checkpoint, resize_batch


ROOT = Path(__file__).resolve().parent


def checkpoint_state(checkpoint):
    return checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]


def checkpoint_size(state):
    anchors = state.get("decoder.anchors")
    if anchors is None:
        return 640
    # Nano uses stride 16 and 32. A square image has 5 * (size / 32) ** 2 anchors.
    side = math.isqrt(anchors.shape[1] // 5)
    if side < 8 or 5 * side**2 != anchors.shape[1]:
        raise ValueError("Expected D-FINE Nano anchors for a square input image")
    return side * 32


def infer(path, image, device, threshold, threads=None):
    if threads is not None:
        torch.set_num_threads(threads)
    sys.path.insert(0, str(ROOT / "upstream"))
    from src.core import YAMLConfig

    checkpoint = load_checkpoint(path)
    state = checkpoint_state(checkpoint)
    size = checkpoint_size(state)
    num_classes = state["decoder.dec_score_head.0.weight"].shape[0]
    config = YAMLConfig(
        str(ROOT / "upstream/configs/dfine/custom/dfine_hgnetv2_n_custom.yml"),
        num_classes=num_classes, remap_mscoco_category=False,
        eval_spatial_size=[size, size], HGNetv2={"pretrained": False},
    )
    model = config.model.to(device).eval()
    model.load_state_dict(state, strict=True)
    postprocessor = config.postprocessor.to(device).eval()
    with torch.inference_mode():
        batch = resize_batch([image], size, device)
        detections = postprocessor(model(batch), torch.tensor([image.size], device=device))[0]
        keep = detections["scores"] >= threshold
        detections = {key: value[keep] for key, value in detections.items()}
    return detection_records(detections, dict(enumerate(checkpoint.get("class_names", []))))
