import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_common import run_transformers


def run_checkpoint(*args, **kwargs):
    from backend import build
    from training_common import infer_checkpoint

    return infer_checkpoint("rt-detr", build, *args, **kwargs)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

    run_transformers(
        RTDetrForObjectDetection, RTDetrImageProcessor,
        onnx_model=Path(__file__).with_name("weights") / "rtdetr_r18vd_coco.onnx",
        checkpoint_runner=run_checkpoint,
    )
