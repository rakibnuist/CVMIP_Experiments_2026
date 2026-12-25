"""Semantic segmentation loss: Cross-Entropy + Soft Dice + optional Lovász-Softmax & Box-Mask Projection."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.constants import IGNORE_INDEX
from src.losses.lovasz_loss import box_mask_projection_loss, lovasz_softmax_loss


def build_box_aware_weight_map(
    masks: torch.Tensor,
    boxes_list: list[torch.Tensor],
    beta: float = 0.5,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Build a mean-normalized spatial weight map upweighting pixels inside vehicle boxes."""
    batch_size, h, w = masks.shape
    device = masks.device
    img_area = float(h * w)
    weights = torch.ones((batch_size, h, w), device=device, dtype=torch.float32)

    for b in range(batch_size):
        boxes = boxes_list[b]
        if boxes.numel() == 0:
            continue
        boxes_cpu = boxes.detach().cpu().tolist()
        for x1, y1, x2, y2 in boxes_cpu:
            ix1 = max(0, min(w - 1, int(math.floor(x1))))
            iy1 = max(0, min(h - 1, int(math.floor(y1))))
            ix2 = max(ix1 + 1, min(w, int(math.ceil(x2))))
            iy2 = max(iy1 + 1, min(h, int(math.ceil(y2))))
            box_rel_area = max(((ix2 - ix1) * (iy2 - iy1)) / img_area, 0.005)
            bonus = min(max(beta * math.sqrt(0.08 / box_rel_area), 0.25), 1.5)
            region = weights[b, iy1:iy2, ix1:ix2]
            weights[b, iy1:iy2, ix1:ix2] = torch.maximum(region, torch.full_like(region, 1.0 + bonus))

        valid = masks[b] != ignore_index
        if valid.any():
            mean_w = weights[b][valid].mean().clamp(min=1e-4)
            weights[b] = weights[b] / mean_w

    return weights


class SegmentationLoss(nn.Module):
    """Combined Cross-Entropy + Multi-Class Soft Dice + optional Lovász-Softmax & Box-Mask Projection."""

    def __init__(
        self,
        num_classes: int = 5,
        ignore_index: int = IGNORE_INDEX,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        lovasz_weight: float = 0.0,
        box_proj_weight: float = 0.0,
        use_box_aware_seg: bool = False,
        box_seg_beta: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.lovasz_weight = float(lovasz_weight)
        self.box_proj_weight = float(box_proj_weight)
        self.use_box_aware_seg = bool(use_box_aware_seg)
        self.box_seg_beta = float(box_seg_beta)
        self.smooth = float(smooth)

    def _soft_dice_loss(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        valid = masks != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        probs = F.softmax(logits, dim=1)
        safe_targets = torch.where(valid, masks, torch.zeros_like(masks))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_f = valid.unsqueeze(1).float()
        probs = probs * valid_f
        one_hot = one_hot * valid_f

        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        present = one_hot.sum(dim=dims) > 0
        dice_per_cls = (2.0 * inter + self.smooth) / (denom + self.smooth)
        if present.any():
            return 1.0 - dice_per_cls[present].mean()
        return 1.0 - dice_per_cls.mean()

    def forward(
        self,
        seg_logits: torch.Tensor,
        masks: torch.Tensor,
        boxes_list: list[torch.Tensor] | None = None,
        labels_list: list[torch.Tensor] | None = None,
        difficult_list: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        logits_f = seg_logits.float()
        ce_map = F.cross_entropy(logits_f, masks, ignore_index=self.ignore_index, reduction="none")
        valid = masks != self.ignore_index

        if self.use_box_aware_seg and boxes_list is not None:
            w_map = build_box_aware_weight_map(
                masks, boxes_list, beta=self.box_seg_beta, ignore_index=self.ignore_index
            )
            loss_ce = (ce_map * w_map)[valid].mean() if valid.any() else logits_f.sum() * 0.0
        else:
            loss_ce = ce_map[valid].mean() if valid.any() else logits_f.sum() * 0.0

        loss_dice = self._soft_dice_loss(logits_f, masks)
        total = self.ce_weight * loss_ce + self.dice_weight * loss_dice

        out: dict[str, torch.Tensor] = {
            "loss_seg_ce": loss_ce.detach(),
            "loss_seg_dice": loss_dice.detach(),
        }
        if self.lovasz_weight > 0.0:
            loss_lov = lovasz_softmax_loss(logits_f, masks, ignore_index=self.ignore_index)
            total = total + self.lovasz_weight * loss_lov
            out["loss_seg_lovasz"] = loss_lov.detach()
        if self.box_proj_weight > 0.0 and boxes_list is not None and labels_list is not None:
            loss_bp = box_mask_projection_loss(logits_f, boxes_list, labels_list, difficult_list)
            total = total + self.box_proj_weight * loss_bp
            out["loss_seg_boxproj"] = loss_bp.detach()

        out["loss_seg"] = total
        return out
