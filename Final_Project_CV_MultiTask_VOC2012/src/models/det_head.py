"""Anchor-free FCOS / QFL-VFL multi-scale detection head with optional Seg-RoI verification."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

from src.models.fpn import ConvGNReLU


class Scale(nn.Module):
    """Learnable per-level scalar multiplier for box distance regression."""

    def __init__(self, init_value: float = 1.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init_value), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class FCOSDetectionHead(nn.Module):
    """Multi-scale anchor-free detection head supporting P2..P5 and IoU-aware VFL/QFL.

    When `use_qfl=True`:
        - Classification logits directly predict joint class * IoU quality score (Varifocal Loss),
          eliminating train/test misalignment between classification and box localization.
    When `use_qfl=False`:
        - Classic FCOS-v2 with separate centerness branch on the regression tower.
    """

    def __init__(
        self,
        in_channels: int = 128,
        num_classes: int = 4,
        num_convs: int = 2,
        strides: tuple[int, ...] = (4, 8, 16, 32),
        prior_prob: float = 0.01,
        use_qfl: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.use_qfl = bool(use_qfl)

        self.cls_tower = nn.Sequential(*[ConvGNReLU(in_channels, in_channels) for _ in range(num_convs)])
        self.reg_tower = nn.Sequential(*[ConvGNReLU(in_channels, in_channels) for _ in range(num_convs)])

        self.cls_logits = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)
        self.reg_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.ctr_logits = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])
        self._init_weights(prior_prob)

    def _init_weights(self, prior_prob: float) -> None:
        for module in (self.cls_logits, self.reg_pred, self.ctr_logits):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.constant_(module.bias, 0.0)
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_val)

    def forward(
        self,
        pyramid_feats: list[torch.Tensor],
        return_tower_feats: bool = False,
    ) -> dict[str, list[torch.Tensor]]:
        cls_outs: list[torch.Tensor] = []
        reg_outs: list[torch.Tensor] = []
        ctr_outs: list[torch.Tensor] = []
        cls_feats_list: list[torch.Tensor] = []

        for feat, scale_layer in zip(pyramid_feats, self.scales):
            c_feat = self.cls_tower(feat)
            r_feat = self.reg_tower(feat)

            cls_outs.append(self.cls_logits(c_feat))
            reg_raw = torch.clamp(scale_layer(self.reg_pred(r_feat)), min=-4.0, max=4.0)
            reg_outs.append(torch.exp(reg_raw))
            ctr_outs.append(self.ctr_logits(r_feat))

            if return_tower_feats:
                cls_feats_list.append(c_feat)

        out: dict[str, list[torch.Tensor]] = {
            "cls_logits": cls_outs,
            "reg_preds": reg_outs,
            "ctr_logits": ctr_outs,
        }
        if return_tower_feats:
            out["cls_feats"] = cls_feats_list
        return out

    @torch.no_grad()
    def decode(
        self,
        det_outputs: dict[str, list[torch.Tensor]],
        img_size: int = 320,
        score_thresh: float = 0.05,
        nms_iou_thresh: float = 0.5,
        max_dets_per_img: int = 100,
        pre_nms_topk: int = 300,
        seg_logits: torch.Tensor | None = None,
        seg_verify_alpha: float = 0.0,
    ) -> list[dict[str, torch.Tensor]]:
        """Decode multi-scale predictions into per-image boxes/scores/labels.

        If `seg_logits` is provided and `seg_verify_alpha > 0`, applies Cross-Task
        Segmentation-Guided Detection Verification: re-scores each candidate box by
        combining detector confidence with the top-35% pooled segmentation probability
        of the matching foreground class inside the box.
        """
        cls_logits_list = det_outputs["cls_logits"]
        reg_preds_list = det_outputs["reg_preds"]
        ctr_logits_list = det_outputs["ctr_logits"]

        batch_size = cls_logits_list[0].shape[0]
        device = cls_logits_list[0].device

        per_img_boxes: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_img_scores: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
        per_img_labels: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

        for stride, cls_l, reg_p, ctr_l in zip(
            self.strides, cls_logits_list, reg_preds_list, ctr_logits_list
        ):
            _, num_cls, h, w = cls_l.shape
            ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
            xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            centers_x = grid_x.reshape(-1)
            centers_y = grid_y.reshape(-1)

            cls_probs = cls_l.float().sigmoid().permute(0, 2, 3, 1).reshape(batch_size, -1, num_cls)
            if self.use_qfl:
                # VFL/QFL already predicts IoU-calibrated class quality; mild centerness blend stabilizes ranking
                ctr_probs = ctr_l.float().sigmoid().permute(0, 2, 3, 1).reshape(batch_size, -1, 1)
                scores = (cls_probs.clamp(min=1e-12) ** 0.8) * (ctr_probs.clamp(min=1e-12) ** 0.2)
            else:
                ctr_probs = ctr_l.float().sigmoid().permute(0, 2, 3, 1).reshape(batch_size, -1, 1)
                scores = torch.sqrt(torch.clamp(cls_probs * ctr_probs, min=1e-12))

            ltrb = reg_p.float().permute(0, 2, 3, 1).reshape(batch_size, -1, 4) * float(stride)

            for b in range(batch_size):
                sc = scores[b]
                loc_idx, cls_idx = torch.where(sc >= score_thresh)
                if loc_idx.numel() == 0:
                    continue
                cand_scores = sc[loc_idx, cls_idx]
                if cand_scores.numel() > pre_nms_topk:
                    topk_vals, topk_i = torch.topk(cand_scores, k=pre_nms_topk)
                    loc_idx = loc_idx[topk_i]
                    cls_idx = cls_idx[topk_i]
                    cand_scores = topk_vals

                box_ltrb = ltrb[b, loc_idx]
                cx = centers_x[loc_idx]
                cy = centers_y[loc_idx]
                x1 = torch.clamp(cx - box_ltrb[:, 0], 0.0, float(img_size))
                y1 = torch.clamp(cy - box_ltrb[:, 1], 0.0, float(img_size))
                x2 = torch.clamp(cx + box_ltrb[:, 2], 0.0, float(img_size))
                y2 = torch.clamp(cy + box_ltrb[:, 3], 0.0, float(img_size))
                boxes = torch.stack([x1, y1, x2, y2], dim=-1)

                valid = (boxes[:, 2] > boxes[:, 0] + 1.0) & (boxes[:, 3] > boxes[:, 1] + 1.0)
                if valid.any():
                    per_img_boxes[b].append(boxes[valid])
                    per_img_scores[b].append(cand_scores[valid])
                    per_img_labels[b].append(cls_idx[valid])

        seg_probs_cpu = (
            F.softmax(seg_logits.float(), dim=1).detach().cpu()
            if (seg_logits is not None and seg_verify_alpha > 0.0)
            else None
        )

        results: list[dict[str, torch.Tensor]] = []
        for b in range(batch_size):
            if not per_img_boxes[b]:
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), device=device, dtype=torch.float32),
                        "scores": torch.zeros((0,), device=device, dtype=torch.float32),
                        "labels": torch.zeros((0,), device=device, dtype=torch.int64),
                    }
                )
                continue

            boxes = torch.cat(per_img_boxes[b], dim=0)
            scores = torch.cat(per_img_scores[b], dim=0)
            labels = torch.cat(per_img_labels[b], dim=0)

            keep = batched_nms(boxes, scores, labels, nms_iou_thresh)
            keep = keep[:max_dets_per_img]
            boxes_k = boxes[keep]
            scores_k = scores[keep]
            labels_k = labels[keep]

            if seg_probs_cpu is not None and boxes_k.numel() > 0:
                p_img = seg_probs_cpu[b]  # [5, H, W]
                h_s, w_s = p_img.shape[-2:]
                sx = float(w_s) / float(img_size)
                sy = float(h_s) / float(img_size)
                boxes_list = boxes_k.detach().cpu().tolist()
                labels_list = labels_k.detach().cpu().tolist()
                seg_confs = []
                for (bx1, by1, bx2, by2), lbl in zip(boxes_list, labels_list):
                    ix1 = max(0, min(w_s - 1, int(round(bx1 * sx))))
                    iy1 = max(0, min(h_s - 1, int(round(by1 * sy))))
                    ix2 = max(ix1 + 1, min(w_s, int(round(bx2 * sx))))
                    iy2 = max(iy1 + 1, min(h_s, int(round(by2 * sy))))
                    patch = p_img[int(lbl) + 1, iy1:iy2, ix1:ix2].reshape(-1)
                    k_top = max(1, int(0.35 * patch.numel()))
                    seg_confs.append(float(torch.topk(patch, k=k_top).values.mean().item()))
                seg_conf_t = torch.tensor(seg_confs, device=device, dtype=torch.float32).clamp(min=1e-4)
                scores_k = (scores_k.clamp(min=1e-6) ** (1.0 - seg_verify_alpha)) * (seg_conf_t ** seg_verify_alpha)
                order = torch.argsort(scores_k, descending=True)
                boxes_k = boxes_k[order]
                scores_k = scores_k[order]
                labels_k = labels_k[order]

            results.append({"boxes": boxes_k, "scores": scores_k, "labels": labels_k})
        return results
