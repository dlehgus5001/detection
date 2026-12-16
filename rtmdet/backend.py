from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms, box_convert

from loss import detection_loss
from model import RTMDetModel
from training_common import load_checkpoint, load_detector_weights


MODEL_PATH = Path(__file__).resolve().parent / "weights/rtmdet_s_coco.pth"


class RTMDet:
    def __init__(self, model, size, device):
        self.model = model.to(device)
        self.size = size
        self.device = device
        self.config = {}

    def prepare(self, images):
        resized_sizes, arrays = [], []
        for image in images:
            scale = self.size / max(image.size)
            width, height = (max(1, round(length * scale)) for length in image.size)
            resized = image.resize((width, height), Image.Resampling.BILINEAR)
            padded = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
            padded[:height, :width] = np.asarray(resized)
            arrays.append(padded[:, :, ::-1])  # Official RTMDet weights use BGR.
            resized_sizes.append((width, height))
        pixels = torch.from_numpy(np.stack(arrays)).to(self.device).permute(0, 3, 1, 2).float()
        mean = pixels.new_tensor([103.53, 116.28, 123.675])[None, :, None, None]
        std = pixels.new_tensor([57.375, 57.12, 58.395])[None, :, None, None]
        return (pixels - mean) / std, resized_sizes

    def forward_boxes(self, pixels):
        logits, distances = self.model(pixels)
        scores, decoded, points, strides = [], [], [], []
        for score, distance, stride in zip(logits, distances, self.model.bbox_head.strides):
            height, width = score.shape[-2:]
            gy, gx = torch.meshgrid(
                torch.arange(height, device=pixels.device),
                torch.arange(width, device=pixels.device),
                indexing="ij",
            )
            centers = torch.stack((gx, gy), dim=-1).reshape(-1, 2).float() * stride
            ltrb = distance.flatten(2).transpose(1, 2)
            boxes = torch.cat((centers - ltrb[..., :2], centers + ltrb[..., 2:]), dim=-1)
            scores.append(score.flatten(2).transpose(1, 2).float())
            decoded.append(boxes)
            points.append(centers)
            strides.append(centers.new_full((len(centers),), stride))
        return torch.cat(scores, 1), torch.cat(decoded, 1), torch.cat(points), torch.cat(strides)

    def loss(self, images, targets):
        pixels, resized_sizes = self.prepare(images)
        logits, boxes, points, strides = self.forward_boxes(pixels)
        scaled_targets = []
        for target, (width, height) in zip(targets, resized_sizes):
            xyxy = box_convert(target["boxes"].to(self.device), "cxcywh", "xyxy")
            xyxy = xyxy * xyxy.new_tensor([width, height, width, height])
            scaled_targets.append((xyxy, target["labels"].to(self.device)))
        with torch.autocast(device_type=self.device, enabled=False):
            return detection_loss(logits, boxes, points, strides, scaled_targets)

    def predict(self, images, threshold, nms_threshold=0.65):
        pixels, resized_sizes = self.prepare(images)
        logits, boxes, _, _ = self.forward_boxes(pixels)
        results = []
        for image, (width, height), scores, boxes_at_image in zip(images, resized_sizes, logits.sigmoid(), boxes):
            position, labels = (scores >= threshold).nonzero(as_tuple=True)
            scores = scores[position, labels]
            scores, keep = scores.topk(min(30000, len(scores)))
            boxes_at_image = boxes_at_image[position[keep]]
            labels = labels[keep]
            boxes_at_image[:, 0::2].clamp_(0, width).mul_(image.width / width)
            boxes_at_image[:, 1::2].clamp_(0, height).mul_(image.height / height)
            valid = (boxes_at_image[:, 2:] > boxes_at_image[:, :2]).all(dim=1)
            boxes_at_image, scores, labels = boxes_at_image[valid], scores[valid], labels[valid]
            keep = batched_nms(boxes_at_image, scores, labels, nms_threshold)[:300]
            results.append({"boxes": boxes_at_image[keep], "scores": scores[keep], "labels": labels[keep]})
        return results


def build(num_classes, size, device, *, weights=None, config=None, backbone_path=None):
    model = RTMDetModel(num_classes, channels=(32, 64, 128, 256, 512), depths=(1, 2, 2, 1))
    if weights is not None:
        checkpoint = load_checkpoint(weights)
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        load_detector_weights(model, state, (".rtm_cls.",))
    elif config is None:
        checkpoint = load_checkpoint(backbone_path)
        state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        if any(key.startswith(("neck.", "bbox_head.")) for key in state):
            raise ValueError(
                "The backbone path expects CSPNeXt-S ImageNet weights. "
                "Use --weights for RTMDet detector checkpoints."
            )
        backbone_state = {
            key.removeprefix("backbone."): tensor for key, tensor in state.items()
            if key.startswith("backbone.")
        }
        model.backbone.load_state_dict(backbone_state or state, strict=True)
    return RTMDet(model, size, device)
