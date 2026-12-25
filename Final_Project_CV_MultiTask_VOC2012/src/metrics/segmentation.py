"""Vectorized confusion-matrix mIoU evaluator for 5-class semantic segmentation (ignoring void=255)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.data.constants import IGNORE_INDEX, SEG_CLASSES


class SegmentationEvaluator:
    """Computes per-class IoU, 4-class foreground mIoU, 5-class overall mIoU, and pixel accuracy."""

    def __init__(
        self,
        class_names: tuple[str, ...] = SEG_CLASSES,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.ignore_index = int(ignore_index)
        self.reset()

    def reset(self) -> None:
        self.conf_mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, seg_logits: torch.Tensor, targets: torch.Tensor) -> None:
        preds = seg_logits.argmax(dim=1).detach().cpu().numpy()
        gt = targets.detach().cpu().numpy()

        valid = (gt != self.ignore_index) & (gt >= 0) & (gt < self.num_classes)
        if not np.any(valid):
            return

        gt_v = gt[valid].astype(np.int64)
        pr_v = preds[valid].astype(np.int64)
        hist = np.bincount(
            self.num_classes * gt_v + pr_v,
            minlength=self.num_classes * self.num_classes,
        ).reshape(self.num_classes, self.num_classes)
        self.conf_mat += hist

    def compute(self) -> dict[str, Any]:
        tp = np.diag(self.conf_mat).astype(np.float64)
        fp = self.conf_mat.sum(axis=0).astype(np.float64) - tp
        fn = self.conf_mat.sum(axis=1).astype(np.float64) - tp
        denom = tp + fp + fn

        iou = np.where(denom > 0, tp / np.maximum(denom, 1e-12), 0.0)
        per_class_iou = {name: float(iou[i]) for i, name in enumerate(self.class_names)}
        fg_ious = [float(iou[i]) for i in range(1, self.num_classes)]

        total_valid = float(self.conf_mat.sum())
        pixel_acc = float(tp.sum() / max(total_valid, 1.0))

        return {
            "mIoU_fg4": float(np.mean(fg_ious)),
            "mIoU_all5": float(np.mean(iou)),
            "pixel_acc": pixel_acc,
            "per_class_iou": per_class_iou,
            "confusion_matrix": self.conf_mat.tolist(),
        }
