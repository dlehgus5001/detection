import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import MODEL_PATH, build
from detection_common import inference_parser, select_device
from training_common import infer_checkpoint


def main():
    parser = inference_parser(MODEL_PATH)
    parser.add_argument("--nms-threshold", type=float, default=0.65)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Missing RTMDet checkpoint: {args.model}")
    if not 0 <= args.threshold <= 1 or not 0 <= args.nms_threshold <= 1:
        parser.error("thresholds must be between 0 and 1")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    records = infer_checkpoint(
        "rtmdet", build, args.model, image, select_device(args.device), args.threshold,
        threads=args.threads, nms_threshold=args.nms_threshold,
    )
    print(json.dumps(records, ensure_ascii=False))


if __name__ == "__main__":
    main()
