"""Direct-IoU Lovász-Softmax Loss (Berman et al., CVPR 2018) and Box-Mask Projection Consistency Loss."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.constants import IGNORE_INDEX


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute gradient of the Lovász extension w.r.t. sorted errors."""
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    classes: str = "present",
) -> torch.Tensor:
    """Multi-class Lovász-Softmax loss directly optimizing the Jaccard/mIoU surrogate."""
    probs = F.softmax(logits.float(), dim=1)
    num_classes = probs.shape[1]

    # Flatten to [N_valid, C] and [N_valid]
    valid = labels != ignore_index
    if not valid.any():
        return logits.sum() * 0.0

    probs_flat = probs.permute(0, 2, 3, 1)[valid]  # [N, C]
    labels_flat = labels[valid]                    # [N]

    losses: list[torch.Tensor] = []
    class_range = range(num_classes)
    for c in class_range:
        fg = (labels_flat == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        errors = (fg - probs_flat[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def box_mask_projection_loss(
    seg_logits: torch.Tensor,
    gt_boxes_list: list[torch.Tensor],
    gt_labels_list: list[torch.Tensor],
    gt_difficult_list: list[torch.Tensor] | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """BoxInst-inspired 1D horizontal & vertical box-mask projection consistency loss.

    Encourages the segmentation head's class-(c+1) probability inside every GT vehicle box
    to span the full horizontal and vertical extent of the box, directly targeting missed
    foreground vehicle parts inside detected boxes.
    """
    probs = F.softmax(seg_logits.float(), dim=1)  # [B, 5, H, W]
    _, _, h, w = probs.shape
    proj_losses: list[torch.Tensor] = []

    for b, (boxes, labels) in enumerate(zip(gt_boxes_list, gt_labels_list)):
        if boxes.numel() == 0:
            continue
        diff_arr = gt_difficult_list[b].detach().cpu().tolist() if gt_difficult_list is not None else [0] * len(boxes)
        boxes_cpu = boxes.detach().cpu().tolist()
        labels_cpu = labels.detach().cpu().tolist()

        for (x1, y1, x2, y2), lbl, is_diff in zip(boxes_cpu, labels_cpu, diff_arr):
            if is_diff == 1:
                continue
            ix1 = max(0, min(w - 1, int(math.floor(x1))))
            iy1 = max(0, min(h - 1, int(math.floor(y1))))
            ix2 = max(ix1 + 1, min(w, int(math.ceil(x2))))
            iy2 = max(iy1 + 1, min(h, int(math.ceil(y2))))
            if (ix2 - ix1) < 4 or (iy2 - iy1) < 4:
                continue

            patch = probs[b, int(lbl) + 1, iy1:iy2, ix1:ix2]  # [bh, bw]
            # 1D max projections along vertical and horizontal axes
            proj_x = patch.max(dim=0).values  # [bw], target = 1.0
            proj_y = patch.max(dim=1).values  # [bh], target = 1.0

            dice_x = 1.0 - (2.0 * proj_x.sum() + eps) / (proj_x.sum() + float(proj_x.numel()) + eps)
            dice_y = 1.0 - (2.0 * proj_y.sum() + eps) / (proj_y.sum() + float(proj_y.numel()) + eps)
            proj_losses.append(0.5 * (dice_x + dice_y))

    if not proj_losses:
        return seg_logits.sum() * 0.0
    return torch.stack(proj_losses).mean()
