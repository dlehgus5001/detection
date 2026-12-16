import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import build
from evaluation_common import main
from training_common import load_inference_adapter


if __name__ == "__main__":
    main("rtmdet", partial(load_inference_adapter, "rtmdet", build), nms_threshold=0.65)
