import sys
from pathlib import Path

import torch

from training_common import backbone_weights, load_checkpoint, load_detector_weights, model_targets, resize_batch


ROOT = Path(__file__).resolve().parent


class RTDETR:
    def __init__(self, cfg, size, device, imagenet):
        self.model = cfg.model.to(device)
        self.criterion = cfg.criterion.to(device)
        self.postprocessor = cfg.postprocessor.to(device)
        self.size = size
        self.device = device
        self.config = {"imagenet": imagenet}

    def loss(self, images, targets):
        pixels = resize_batch(images, self.size, self.device, imagenet=self.config["imagenet"])
        targets = model_targets(targets, self.device)
        return sum(self.criterion(self.model(pixels, targets), targets).values())

    def predict(self, images, threshold):
        pixels = resize_batch(images, self.size, self.device, imagenet=self.config["imagenet"])
        sizes = torch.tensor([image.size for image in images], device=self.device)
        output = self.postprocessor(self.model(pixels), sizes)
        return [{key: tensor[row["scores"] >= threshold] for key, tensor in row.items()} for row in output]


def build(num_classes, size, device, *, weights=None, config=None):
    sys.path.insert(0, str(ROOT / "upstream"))
    from src.core import YAMLConfig

    imagenet = config["imagenet"] if config is not None else weights is None
    cfg = YAMLConfig(
        str(ROOT / "upstream/configs/rtdetr/rtdetr_r18vd_6x_coco.yml"),
        num_classes=num_classes, remap_mscoco_category=False,
        PResNet={"pretrained": False},
        RTDETR={"multi_scale": None},
        HybridEncoder={"eval_spatial_size": [size, size]},
        RTDETRTransformer={"eval_spatial_size": [size, size]},
    )
    adapter = RTDETR(cfg, size, device, imagenet)
    if weights is not None:
        checkpoint = load_checkpoint(weights)
        state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
        load_detector_weights(adapter.model, state, ("score_head", "denoising_class_embed"))
    elif config is None:
        backbone_weights(adapter.model.backbone, ROOT / "weights/resnet18vd-imagenet.pth")
    return adapter
