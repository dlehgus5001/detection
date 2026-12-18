import math
import sys
from pathlib import Path

import torch

from detection_common import detection_records
from training_common import load_checkpoint, resize_batch


ROOT = Path(__file__).resolve().parent
NANO_CONFIG = ROOT / "upstream/configs/dfine/custom/dfine_hgnetv2_n_custom.yml"


def nano_config_path(min_feature_stride):
    if min_feature_stride == 8:
        return NANO_CONFIG.with_name("dfine_hgnetv2_n_stride8.yml")
    return NANO_CONFIG


def checkpoint_state(checkpoint):
    return checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]


def checkpoint_layout(state):
    anchors = state.get("decoder.anchors")
    if anchors is None:
        return 640, 16
    # Each stride-32 cell has 1 stride-32, 4 stride-16, and optionally 16 stride-8 anchors.
    count = anchors.shape[1]
    for min_feature_stride, anchors_per_cell in ((16, 5), (8, 21)):
        side = math.isqrt(count // anchors_per_cell)
        if side >= 8 and anchors_per_cell * side**2 == count:
            return side * 32, min_feature_stride
    raise ValueError("Expected D-FINE Nano anchors for a square input image")


class DFineDetector:
    def __init__(self, model, postprocessor, size, device):
        self.model = model
        self.postprocessor = postprocessor
        self.size = size
        self.device = device

    def predict(self, images, threshold):
        batch = resize_batch(images, self.size, self.device)
        sizes = torch.tensor([image.size for image in images], device=self.device)
        detections = self.postprocessor(self.model(batch), sizes)
        results = []
        for result in detections:
            keep = result["scores"] >= threshold
            results.append({key: value[keep] for key, value in result.items()})
        return results


def load_inference_adapter(path, device, threads=None):
    if threads is not None:
        torch.set_num_threads(threads)
    sys.path.insert(0, str(ROOT / "upstream"))
    from src.core import YAMLConfig

    checkpoint = load_checkpoint(path)
    state = checkpoint_state(checkpoint)
    size, min_feature_stride = checkpoint_layout(state)
    score_head = state.get("decoder.dec_score_head.0.weight")
    if score_head is None:
        raise ValueError(f"Expected a D-FINE Nano checkpoint: {path}")
    num_classes = score_head.shape[0]
    config = YAMLConfig(
        str(nano_config_path(min_feature_stride)),
        num_classes=num_classes, remap_mscoco_category=False,
        eval_spatial_size=[size, size], HGNetv2={"pretrained": False},
    )
    model = config.model.to(device).eval()
    model.load_state_dict(state, strict=True)
    postprocessor = config.postprocessor.to(device).eval()
    class_names = checkpoint.get("class_names") or [str(index) for index in range(num_classes)]
    return DFineDetector(model, postprocessor, size, device), list(enumerate(class_names))


def infer(path, image, device, threshold, threads=None):
    detector, classes = load_inference_adapter(path, device, threads)
    with torch.inference_mode():
        detections = detector.predict([image], threshold)[0]
    return detection_records(detections, dict(classes))
