import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detection_common import run_transformers


def run_checkpoint(*args, **kwargs):
    from backend import infer

    return infer(*args, **kwargs)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import DFineForObjectDetection, RTDetrImageProcessor

    run_transformers(
        DFineForObjectDetection, RTDetrImageProcessor,
        onnx_model=Path(__file__).with_name("weights") / "dfine_n_coco.onnx",
        checkpoint_runner=run_checkpoint,
    )
