# Copyright (c) OpenMMLab. All rights reserved.
"""RTMDet dynamic soft label assignment, Quality Focal Loss, and GIoU loss."""

import torch
from torch.nn import functional as F
from torchvision.ops import box_iou, generalized_box_iou_loss


@torch.no_grad()
def assign(logits, boxes, points, strides, target_boxes, target_labels):
    inside = (points[:, None] > target_boxes[None, :, :2]) & (points[:, None] < target_boxes[None, :, 2:])
    candidates = inside.all(dim=-1).any(dim=1).nonzero(as_tuple=True)[0]
    if candidates.numel() == 0:
        return candidates, candidates, boxes.new_empty(0)

    candidate_logits = logits[candidates]
    logits_for_targets = candidate_logits[:, target_labels]
    ious = box_iou(boxes[candidates], target_boxes).nan_to_num(nan=0.0, posinf=0.0).clamp_(0, 1)
    centers = (target_boxes[:, :2] + target_boxes[:, 2:]) * 0.5
    distances = (points[candidates, None] - centers[None, :]).norm(dim=-1) / strides[candidates, None]
    center_cost = 10.0 ** (distances - 3.0)

    # The target class has a soft IoU target. Every other class has a zero target.
    negative_cost = F.softplus(candidate_logits) * candidate_logits.sigmoid().square()
    positive_cost = F.binary_cross_entropy_with_logits(logits_for_targets, ious, reduction="none")
    positive_cost *= (ious - logits_for_targets.sigmoid()).square()
    classification_cost = negative_cost.sum(dim=1, keepdim=True) - negative_cost[:, target_labels] + positive_cost
    cost = classification_cost - 3 * (ious + 1e-7).log() + center_cost

    topk = min(13, len(candidates))
    dynamic_k = ious.topk(topk, dim=0).values.sum(dim=0).long().clamp_(min=1)
    lowest_cost = cost.topk(topk, dim=0, largest=False).indices
    keep = torch.arange(topk, device=boxes.device)[:, None] < dynamic_k
    matches = torch.zeros_like(cost, dtype=torch.bool).scatter_(0, lowest_cost, keep)

    multiple_matches = matches.sum(dim=1) > 1
    lowest_target = F.one_hot(cost.argmin(dim=1), num_classes=len(target_boxes)).bool()
    matches = torch.where(multiple_matches[:, None], lowest_target, matches)
    foreground = matches.any(dim=1)
    gt_indices = matches[foreground].long().argmax(dim=1)
    return candidates[foreground], gt_indices, ious[foreground, gt_indices]


def detection_loss(logits, boxes, points, strides, targets):
    cls_loss = logits.new_zeros(())
    bbox_loss = boxes.new_zeros(())
    normalizer = boxes.new_zeros(())
    for scores, predictions, (target_boxes, target_labels) in zip(logits, boxes, targets):
        indices, gt_indices, quality = assign(scores, predictions, points, strides, target_boxes, target_labels)
        soft_labels = torch.zeros_like(scores)
        soft_labels[indices, target_labels[gt_indices]] = quality

        bce = F.binary_cross_entropy_with_logits(scores, soft_labels, reduction="none")
        cls_loss += (bce * (soft_labels - scores.sigmoid()).square()).sum()

        positive = quality > 0
        giou = generalized_box_iou_loss(predictions[indices[positive]], target_boxes[gt_indices[positive]])
        bbox_loss += (giou * quality[positive]).sum()
        normalizer += quality.sum()

    return (cls_loss + 2 * bbox_loss) / normalizer.clamp(min=1)
