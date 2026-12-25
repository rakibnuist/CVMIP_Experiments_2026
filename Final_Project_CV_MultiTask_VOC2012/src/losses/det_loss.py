"""Multi-scale anchor-free FCOS / Varifocal-QFL detection loss calibrated for 320x320 VOC 2012."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Element-wise sigmoid focal loss."""
    prob = torch.sigmoid(logits)
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * ((1.0 - p_t) ** gamma) * ce_loss


def varifocal_loss(
    logits: torch.Tensor,
    iou_targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Varifocal Loss (Zhang et al., CVPR 2021) supervising positives with continuous box IoU."""
    prob = torch.sigmoid(logits)
    focal_weight = torch.where(iou_targets > 0.0, iou_targets, alpha * (prob ** gamma))
    bce = F.binary_cross_entropy_with_logits(logits, iou_targets, reduction="none")
    return focal_weight * bce


def box_iou_and_giou_ltrb(
    pred_ltrb: torch.Tensor,
    target_ltrb: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (iou, giou_loss) from positive (l, t, r, b) box distances."""
    pl, pt, pr, pb = pred_ltrb.unbind(dim=-1)
    tl, tt, tr, tb = target_ltrb.unbind(dim=-1)

    pred_area = (pl + pr) * (pt + pb)
    target_area = (tl + tr) * (tt + tb)

    w_inter = torch.minimum(pl, tl) + torch.minimum(pr, tr)
    h_inter = torch.minimum(pt, tt) + torch.minimum(pb, tb)
    area_inter = w_inter.clamp(min=0.0) * h_inter.clamp(min=0.0)
    area_union = (pred_area + target_area - area_inter).clamp(min=eps)
    iou = (area_inter / area_union).clamp(0.0, 1.0)

    w_enclose = torch.maximum(pl, tl) + torch.maximum(pr, tr)
    h_enclose = torch.maximum(pt, tt) + torch.maximum(pb, tb)
    area_enclose = (w_enclose * h_enclose).clamp(min=eps)

    giou = iou - (area_enclose - area_union) / area_enclose
    return iou, 1.0 - giou


def giou_loss_ltrb(
    pred_ltrb: torch.Tensor,
    target_ltrb: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute Generalized IoU loss directly from positive (l, t, r, b) box distances."""
    _, giou_l = box_iou_and_giou_ltrb(pred_ltrb, target_ltrb, eps=eps)
    return giou_l


class FCOSLoss(nn.Module):
    """Multi-scale anchor-free FCOS / Varifocal-QFL loss supporting P3..P5 or P2..P5."""

    DEFAULT_RANGES_3 = ((0.0, 48.0), (48.0, 112.0), (112.0, 1e8))
    DEFAULT_RANGES_4 = ((0.0, 28.0), (28.0, 60.0), (60.0, 128.0), (128.0, 1e8))

    def __init__(
        self,
        num_classes: int = 4,
        strides: tuple[int, ...] = (4, 8, 16, 32),
        size_ranges: tuple[tuple[float, float], ...] | None = None,
        center_sampling_radius: float = 1.5,
        cls_weight: float = 1.0,
        reg_weight: float = 1.5,
        ctr_weight: float = 0.5,
        use_qfl: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = tuple(strides)
        if size_ranges is not None:
            self.size_ranges = tuple(size_ranges)
        elif len(self.strides) == 4:
            self.size_ranges = self.DEFAULT_RANGES_4
        else:
            self.size_ranges = self.DEFAULT_RANGES_3
        self.center_sampling_radius = float(center_sampling_radius)
        self.cls_weight = float(cls_weight)
        self.reg_weight = float(reg_weight)
        self.ctr_weight = float(ctr_weight)
        self.use_qfl = bool(use_qfl)

    def _compute_grid_points(
        self,
        shapes: list[tuple[int, int]],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_pts: list[torch.Tensor] = []
        all_strides: list[torch.Tensor] = []
        all_ranges: list[torch.Tensor] = []

        for (h, w), stride, (lo, hi) in zip(shapes, self.strides, self.size_ranges):
            ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * float(stride)
            xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * float(stride)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
            n = pts.shape[0]
            all_pts.append(pts)
            all_strides.append(torch.full((n,), float(stride), device=device, dtype=torch.float32))
            all_ranges.append(
                torch.tensor([lo, hi], device=device, dtype=torch.float32).unsqueeze(0).expand(n, 2)
            )

        return (
            torch.cat(all_pts, dim=0),
            torch.cat(all_strides, dim=0),
            torch.cat(all_ranges, dim=0),
        )

    def _assign_targets_single(
        self,
        points: torch.Tensor,
        strides: torch.Tensor,
        ranges: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_pts = points.shape[0]
        device = points.device

        cls_idx_target = torch.full((num_pts,), -1, device=device, dtype=torch.int64)
        reg_target = torch.zeros((num_pts, 4), device=device, dtype=torch.float32)
        pos_mask = torch.zeros((num_pts,), device=device, dtype=torch.bool)

        if gt_boxes.numel() == 0:
            return cls_idx_target, reg_target, pos_mask

        num_gt = gt_boxes.shape[0]
        xs = points[:, 0:1]
        ys = points[:, 1:2]

        l = xs - gt_boxes[:, 0].unsqueeze(0)
        t = ys - gt_boxes[:, 1].unsqueeze(0)
        r = gt_boxes[:, 2].unsqueeze(0) - xs
        b = gt_boxes[:, 3].unsqueeze(0) - ys
        ltrb = torch.stack([l, t, r, b], dim=-1)

        inside_box = ltrb.min(dim=-1).values > 0.0

        cx = 0.5 * (gt_boxes[:, 0] + gt_boxes[:, 2]).unsqueeze(0)
        cy = 0.5 * (gt_boxes[:, 1] + gt_boxes[:, 3]).unsqueeze(0)
        rad = self.center_sampling_radius * strides.unsqueeze(1)

        xmin_c = torch.maximum(gt_boxes[:, 0].unsqueeze(0), cx - rad)
        ymin_c = torch.maximum(gt_boxes[:, 1].unsqueeze(0), cy - rad)
        xmax_c = torch.minimum(gt_boxes[:, 2].unsqueeze(0), cx + rad)
        ymax_c = torch.minimum(gt_boxes[:, 3].unsqueeze(0), cy + rad)

        inside_center = (xs > xmin_c) & (xs < xmax_c) & (ys > ymin_c) & (ys < ymax_c)

        max_ltrb = ltrb.max(dim=-1).values
        in_range = (max_ltrb >= ranges[:, 0:1]) & (max_ltrb <= ranges[:, 1:2])

        valid = inside_box & inside_center & in_range

        # Fallback guarantees every GT box (especially tiny cars) gets at least one positive point
        unmatched_gt = ~valid.any(dim=0)
        if unmatched_gt.any():
            for m in torch.where(unmatched_gt)[0].tolist():
                box_w = gt_boxes[m, 2] - gt_boxes[m, 0]
                box_h = gt_boxes[m, 3] - gt_boxes[m, 1]
                half_max = 0.5 * torch.maximum(box_w, box_h)
                lvl_match = (half_max >= ranges[:, 0]) & (half_max <= ranges[:, 1])
                cand = inside_box[:, m] & lvl_match
                if not cand.any():
                    cand = lvl_match
                cand_idx = torch.where(cand)[0]
                if cand_idx.numel() > 0:
                    dist2 = (points[cand_idx, 0] - cx[0, m]) ** 2 + (points[cand_idx, 1] - cy[0, m]) ** 2
                    best_pt = cand_idx[torch.argmin(dist2)]
                    valid[best_pt, m] = True

        areas = ((gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])).unsqueeze(0).expand(num_pts, num_gt)
        areas_masked = torch.where(valid, areas, torch.full_like(areas, 1e12))
        min_area, min_gt_idx = areas_masked.min(dim=1)

        pos_mask = min_area < 1e11
        if pos_mask.any():
            pos_pts = torch.where(pos_mask)[0]
            assigned_gt = min_gt_idx[pos_pts]
            cls_idx_target[pos_pts] = gt_labels[assigned_gt]
            raw_ltrb = ltrb[pos_pts, assigned_gt].clamp(min=1e-2)
            reg_target[pos_pts] = raw_ltrb / strides[pos_pts].unsqueeze(1)

        return cls_idx_target, reg_target, pos_mask

    def forward(
        self,
        det_outputs: dict[str, list[torch.Tensor]],
        gt_boxes_list: list[torch.Tensor],
        gt_labels_list: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        cls_logits_list = det_outputs["cls_logits"]
        reg_preds_list = det_outputs["reg_preds"]
        ctr_logits_list = det_outputs["ctr_logits"]

        batch_size = cls_logits_list[0].shape[0]
        device = cls_logits_list[0].device
        shapes = [(x.shape[-2], x.shape[-1]) for x in cls_logits_list]

        points, strides, ranges = self._compute_grid_points(shapes, device)

        cls_logits = torch.cat(
            [x.float().permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes) for x in cls_logits_list],
            dim=1,
        )
        reg_preds = torch.cat(
            [x.float().permute(0, 2, 3, 1).reshape(batch_size, -1, 4) for x in reg_preds_list],
            dim=1,
        )
        ctr_logits = torch.cat(
            [x.float().permute(0, 2, 3, 1).reshape(batch_size, -1) for x in ctr_logits_list],
            dim=1,
        )

        cls_idx_b: list[torch.Tensor] = []
        reg_targets_b: list[torch.Tensor] = []
        pos_masks_b: list[torch.Tensor] = []

        for b in range(batch_size):
            c_idx, r_t, p_m = self._assign_targets_single(
                points,
                strides,
                ranges,
                gt_boxes_list[b].to(device=device, dtype=torch.float32),
                gt_labels_list[b].to(device=device, dtype=torch.int64),
            )
            cls_idx_b.append(c_idx)
            reg_targets_b.append(r_t)
            pos_masks_b.append(p_m)

        cls_idx_all = torch.stack(cls_idx_b, dim=0)    # [B, N]
        reg_targets = torch.stack(reg_targets_b, dim=0) # [B, N, 4]
        pos_masks = torch.stack(pos_masks_b, dim=0)     # [B, N]

        num_pos = pos_masks.sum().float().clamp(min=1.0)
        cls_targets = torch.zeros_like(cls_logits)

        if pos_masks.any():
            pos_reg_pred = reg_preds[pos_masks]
            pos_reg_tgt = reg_targets[pos_masks]
            pos_ctr_logit = ctr_logits[pos_masks]

            lr_min = torch.minimum(pos_reg_tgt[:, 0], pos_reg_tgt[:, 2])
            lr_max = torch.maximum(pos_reg_tgt[:, 0], pos_reg_tgt[:, 2]).clamp(min=1e-6)
            tb_min = torch.minimum(pos_reg_tgt[:, 1], pos_reg_tgt[:, 3])
            tb_max = torch.maximum(pos_reg_tgt[:, 1], pos_reg_tgt[:, 3]).clamp(min=1e-6)
            ctr_targets = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max)).clamp(0.0, 1.0)

            pred_iou, giou_l = box_iou_and_giou_ltrb(pos_reg_pred, pos_reg_tgt)
            loss_ctr = F.binary_cross_entropy_with_logits(pos_ctr_logit, ctr_targets, reduction="sum") / num_pos

            pos_b, pos_n = torch.where(pos_masks)
            pos_c = cls_idx_all[pos_b, pos_n]

            if self.use_qfl:
                iou_q = pred_iou.detach().clamp(min=0.05, max=1.0)
                cls_targets[pos_b, pos_n, pos_c] = iou_q
                q_norm = cls_targets.sum().clamp(min=1.0)
                loss_cls = varifocal_loss(cls_logits, cls_targets, alpha=0.75, gamma=2.0).sum() / q_norm
                reg_w = 0.5 * ctr_targets + 0.5 * iou_q.clamp(min=0.2)
                loss_reg = (giou_l * reg_w).sum() / reg_w.sum().clamp(min=1e-4)
            else:
                cls_targets[pos_b, pos_n, pos_c] = 1.0
                loss_cls = sigmoid_focal_loss(cls_logits, cls_targets).sum() / num_pos
                loss_reg = (giou_l * ctr_targets).sum() / ctr_targets.sum().clamp(min=1e-4)
        else:
            if self.use_qfl:
                loss_cls = varifocal_loss(cls_logits, cls_targets, alpha=0.75, gamma=2.0).sum()
            else:
                loss_cls = sigmoid_focal_loss(cls_logits, cls_targets).sum()
            loss_reg = reg_preds.sum() * 0.0
            loss_ctr = ctr_logits.sum() * 0.0

        total = (
            self.cls_weight * loss_cls
            + self.reg_weight * loss_reg
            + self.ctr_weight * loss_ctr
        )
        return {
            "loss_det": total,
            "loss_det_cls": loss_cls.detach(),
            "loss_det_reg": loss_reg.detach(),
            "loss_det_ctr": loss_ctr.detach(),
            "num_pos": num_pos.detach(),
        }
