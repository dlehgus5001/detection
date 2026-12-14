import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet50
from torchvision.ops import batched_nms, box_convert

from training_common import backbone_weights, load_checkpoint, load_detector_weights


ROOT = Path(__file__).resolve().parent


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.encoder = resnet50(weights=None)
        self.encoder.fc = nn.Identity()
        if pretrained:
            backbone_weights(self.encoder, ROOT.parent / "weights/resnet50-imagenet.pth")
        self.projections = nn.ModuleList(nn.Conv2d(channels, channels // 4, 1) for channels in (512, 1024, 2048))

    def forward(self, images):
        model = self.encoder
        stem = model.maxpool(model.relu(model.bn1(model.conv1(images))))
        dark3 = model.layer2(model.layer1(stem))
        dark4 = model.layer3(dark3)
        levels = (dark3, dark4, model.layer4(dark4))
        return {
            name: projection(feature)
            for name, projection, feature in zip(("dark3", "dark4", "dark5"), self.projections, levels)
        }


class YOLOXDetector:
    def __init__(self, model, size, device, imagenet):
        self.model = model.to(device)
        self.size = size
        self.device = device
        self.config = {"imagenet": imagenet}

    def prepare(self, images):
        from infer import preprocess

        rows, scales = [], []
        for image in images:
            sample = np.asarray(image)
            if not self.config["imagenet"]:
                sample = sample[:, :, ::-1].copy()
            pixels, scale = preprocess(sample, self.size, self.size)
            rows.append(pixels[0])
            scales.append(scale)
        batch = torch.from_numpy(np.stack(rows)).to(self.device)
        if self.config["imagenet"]:
            mean = batch.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = batch.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            batch = (batch.div_(255) - mean) / std
        return batch, scales

    def loss(self, images, targets):
        pixels, scales = self.prepare(images)
        max_objects = max(1, max(len(target["labels"]) for target in targets))
        padded = pixels.new_zeros((len(images), max_objects, 5))
        for index, (image, target, scale) in enumerate(zip(images, targets, scales)):
            count = len(target["labels"])
            width, height = image.size
            padded[index, :count, 0] = target["labels"].to(self.device)
            padded[index, :count, 1:] = target["boxes"].to(self.device) * pixels.new_tensor(
                [width * scale, height * scale, width * scale, height * scale]
            )
        return self.model(pixels, padded)["total_loss"]

    def predict(self, images, threshold, nms_threshold=0.45):
        pixels, scales = self.prepare(images)
        results = []
        for image, scale, output in zip(images, scales, self.model(pixels)):
            scores, labels = output[:, 5:].max(dim=-1)
            scores = scores * output[:, 4]
            hits = scores >= threshold
            scores, labels = scores[hits], labels[hits]
            boxes = box_convert(output[hits, :4] / scale, "cxcywh", "xyxy")
            boxes[:, 0::2].clamp_(0, image.width)
            boxes[:, 1::2].clamp_(0, image.height)
            keep = batched_nms(boxes, scores, labels, nms_threshold)[:300]
            results.append({"scores": scores[keep], "labels": labels[keep], "boxes": boxes[keep]})
        return results


def build(num_classes, size, device, *, weights=None, config=None):
    sys.path.insert(0, str(ROOT / "upstream"))
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    imagenet = config["imagenet"] if config is not None else weights is None
    neck = YOLOPAFPN(depth=0.33, width=0.5)
    if imagenet:
        neck.backbone = ResNetBackbone(pretrained=config is None)
    head = YOLOXHead(num_classes, width=0.5)
    model = YOLOX(neck, head)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps = 1e-3
            module.momentum = 0.03
    head.initialize_biases(0.01)
    if weights is not None:
        load_detector_weights(model, load_checkpoint(weights)["model"], ("head.cls_preds.",))
    return YOLOXDetector(model, size, device, imagenet)
