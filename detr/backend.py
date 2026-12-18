from functools import partial

import torch
from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor

from training_common import backbone_weights, model_targets, resize_batch


BACKBONE_LR_MULTIPLIER = 0.1


def fp32_detection_loss(
    loss_function, logits, labels, device, pred_boxes, config, outputs_class=None, outputs_coord=None
):
    with torch.autocast(device_type=device.type, enabled=False):
        finite = torch.isfinite(logits).all() & torch.isfinite(pred_boxes).all()
        if outputs_class is not None:
            finite = finite & torch.isfinite(outputs_class).all() & torch.isfinite(outputs_coord).all()
        if not finite:
            raise FloatingPointError("DETR predicted NaN or Inf values before box matching")

        return loss_function(
            logits.float(), labels, device, pred_boxes.float(), config,
            outputs_class.float() if outputs_class is not None else None,
            outputs_coord.float() if outputs_coord is not None else None,
        )


class DETR:
    def __init__(self, model, size, device):
        self.model = model.to(device)
        self.model.loss_function = partial(fp32_detection_loss, self.model.loss_function)
        self.size = size
        self.device = device
        self.config = model.config.to_dict()
        self.processor = DetrImageProcessor()

    def optimizer_param_groups(self, base_lr):
        backbone_parameters = set(self.model.model.backbone.parameters())
        trainable_parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        return [
            {"params": [parameter for parameter in trainable_parameters if parameter not in backbone_parameters]},
            {
                "params": [parameter for parameter in trainable_parameters if parameter in backbone_parameters],
                "lr": base_lr * BACKBONE_LR_MULTIPLIER,
            },
        ]

    def loss(self, images, targets):
        pixels = resize_batch(images, self.size, self.device, imagenet=True)
        return self.model(pixel_values=pixels, labels=model_targets(targets, self.device, "class_labels")).loss

    def predict(self, images, threshold):
        pixels = resize_batch(images, self.size, self.device, imagenet=True)
        output = self.model(pixel_values=pixels)
        sizes = torch.tensor([(image.height, image.width) for image in images], device=self.device)
        return self.processor.post_process_object_detection(output, threshold=threshold, target_sizes=sizes)


def build(num_classes, size, device, *, weights=None, config=None, backbone_path=None, backbone_stride=32):
    if config is not None:
        model = DetrForObjectDetection(DetrConfig.from_dict(config))
    elif weights is not None:
        if not weights.is_dir():
            raise ValueError("DETR --weights must be a local Hugging Face model directory")
        model = DetrForObjectDetection.from_pretrained(
            weights, local_files_only=True, use_pretrained_backbone=False, num_labels=num_classes,
            ignore_mismatched_sizes=True, auxiliary_loss=True,
        )
    else:
        model = DetrForObjectDetection(DetrConfig(
            backbone="resnet50", use_timm_backbone=True, use_pretrained_backbone=False, num_labels=num_classes,
            auxiliary_loss=True,
            dilation=backbone_stride in (8, 16),
            backbone_kwargs={"output_stride": 8} if backbone_stride == 8 else None,
        ))
        backbone_weights(model.model.backbone.conv_encoder.model, backbone_path)
    return DETR(model, size, device)
