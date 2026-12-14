from pathlib import Path

import torch
from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor

from training_common import backbone_weights, model_targets, resize_batch


class DETR:
    def __init__(self, model, size, device):
        self.model = model.to(device)
        self.size = size
        self.device = device
        self.config = model.config.to_dict()
        self.processor = DetrImageProcessor()

    def loss(self, images, targets):
        pixels = resize_batch(images, self.size, self.device, imagenet=True)
        return self.model(pixel_values=pixels, labels=model_targets(targets, self.device, "class_labels")).loss

    def predict(self, images, threshold):
        pixels = resize_batch(images, self.size, self.device, imagenet=True)
        output = self.model(pixel_values=pixels)
        sizes = torch.tensor([(image.height, image.width) for image in images], device=self.device)
        return self.processor.post_process_object_detection(output, threshold=threshold, target_sizes=sizes)


def build(num_classes, size, device, *, weights=None, config=None):
    if config is not None:
        model = DetrForObjectDetection(DetrConfig.from_dict(config))
    elif weights is not None:
        if not weights.is_dir():
            raise ValueError("DETR --weights must be a local Hugging Face model directory")
        model = DetrForObjectDetection.from_pretrained(
            weights, local_files_only=True, use_pretrained_backbone=False, num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
    else:
        model = DetrForObjectDetection(DetrConfig(
            backbone="resnet50", use_timm_backbone=True, use_pretrained_backbone=False, num_labels=num_classes,
        ))
        backbone_weights(
            model.model.backbone.conv_encoder.model,
            Path(__file__).resolve().parents[1] / "weights/resnet50-imagenet.pth",
        )
    return DETR(model, size, device)
