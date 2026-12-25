"""Stage-2 Cross-Task Refinement Modules: DetBoxSegRefiner (DetBox->Seg) & MaskGuidedRoIRefiner (SegMask->Det)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou, generalized_box_iou, roi_align

from src.models.fpn import _gn


@torch.no_grad()
def rasterize_det_box_attention(
    det_preds: list[dict[str, torch.Tensor]],
    out_h: int,
    out_w: int,
    img_size: int,
    num_det_classes: int,
    device: torch.device,
    score_thresh: float = 0.15,
    max_boxes: int = 20,
    expand_cells: int = 1,
) -> torch.Tensor:
    """Rasterize decoded detection boxes into a soft [B, C+1, out_h, out_w] spatial box attention map.

    Channels 0..C-1 hold per-class maximum detection confidence at each spatial cell covered
    by a predicted box; channel C holds the union foreground box attention max_c.
    """
    batch_size = len(det_preds)
    box_map = torch.zeros((batch_size, num_det_classes + 1, out_h, out_w), device=device, dtype=torch.float32)
    sx = float(out_w) / float(img_size)
    sy = float(out_h) / float(img_size)

    for b, pred in enumerate(det_preds):
        boxes = pred["boxes"]
        scores = pred["scores"]
        labels = pred["labels"]
        if boxes.numel() == 0:
            continue
        keep = scores >= score_thresh
        if not keep.any():
            continue
        b_list = boxes[keep][:max_boxes].detach().cpu().tolist()
        s_list = scores[keep][:max_boxes].detach().cpu().tolist()
        l_list = labels[keep][:max_boxes].detach().cpu().tolist()

        for (x1, y1, x2, y2), sc, lbl in zip(b_list, s_list, l_list):
            c = int(lbl)
            if not (0 <= c < num_det_classes):
                continue
            ix1 = max(0, min(out_w - 1, int(math.floor(x1 * sx)) - expand_cells))
            iy1 = max(0, min(out_h - 1, int(math.floor(y1 * sy)) - expand_cells))
            ix2 = max(ix1 + 1, min(out_w, int(math.ceil(x2 * sx)) + expand_cells))
            iy2 = max(iy1 + 1, min(out_h, int(math.ceil(y2 * sy)) + expand_cells))
            sc_val = float(sc)
            region = box_map[b, c, iy1:iy2, ix1:ix2]
            box_map[b, c, iy1:iy2, ix1:ix2] = torch.clamp(region, min=sc_val)

        box_map[b, num_det_classes] = box_map[b, :num_det_classes].max(dim=0).values

    return box_map


class DetBoxSegRefiner(nn.Module):
    """Detection-Box-Guided Multi-Scale Dilated Segmentation Refiner (DetBox -> Seg).

    Directly implements Assignment Section 3.1 ("using detection-box regions as segmentation
    attention"): injects explicit 5-channel predicted box-region attention + coarse seg probs
    into an atrous (d=1, 3, 6) context refiner with zero-initialized gated residuals, plus a
    zero-initialized residual logit modulator at full resolution.
    """

    def __init__(
        self,
        seg_channels: int = 128,
        num_det_classes: int = 4,
        num_seg_classes: int = 5,
        mid_channels: int = 64,
    ) -> None:
        super().__init__()
        in_ch = seg_channels + num_seg_classes + (num_det_classes + 1)
        self.proj_in = nn.Sequential(
            nn.Conv2d(in_ch, mid_channels, kernel_size=1, bias=False),
            _gn(mid_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        # Multi-scale dilated context branches (d=1, 3, 6) capture full vehicle extent inside boxes
        self.d1 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, dilation=1, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False),
            _gn(mid_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        self.d3 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=3, dilation=3, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False),
            _gn(mid_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        self.d6 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=6, dilation=6, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False),
            _gn(mid_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels * 3, mid_channels, kernel_size=1, bias=False),
            _gn(mid_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Conv2d(mid_channels, seg_channels, kernel_size=1)
        self.residual = nn.Conv2d(mid_channels, seg_channels, kernel_size=1)

        # Zero-init box-prior logit modulator at 320x320: takes [1 - union_box, 4-class box maps] -> 5 seg logits
        self.logit_mod = nn.Conv2d(num_seg_classes, num_seg_classes, kernel_size=1)
        self._zero_init()

    def _zero_init(self) -> None:
        for mod in (self.gate, self.residual, self.logit_mod):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def refine_features(
        self,
        seg_feat: torch.Tensor,
        aux_probs_80: torch.Tensor,
        box_map_80: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([seg_feat, aux_probs_80.detach(), box_map_80.to(dtype=seg_feat.dtype)], dim=1)
        m = self.proj_in(x)
        ctx = self.fuse(torch.cat([self.d1(m), self.d3(m), self.d6(m)], dim=1))
        gate = torch.tanh(self.gate(ctx))
        res = self.residual(ctx)
        return seg_feat * (1.0 + gate) + res

    def modulate_logits(self, seg_logits: torch.Tensor, box_map_80: torch.Tensor) -> torch.Tensor:
        h, w = seg_logits.shape[-2:]
        box_hi = F.interpolate(box_map_80.to(dtype=seg_logits.dtype), size=(h, w), mode="bilinear", align_corners=False)
        # Reorder to match 5 seg classes: [1 - union_fg_box (bg prior), class0..3 box maps]
        bg_prior = 1.0 - box_hi[:, -1:, :, :]
        prior_5 = torch.cat([bg_prior, box_hi[:, :-1, :, :]], dim=1)
        return seg_logits + self.logit_mod(prior_5)


class MaskGuidedRoIRefiner(nn.Module):
    """Learned Stage-2 Cascade Detection Box & Score Refiner driven by Segmentation Masks (SegMask -> Det).

    Crops 1.15x-expanded RoIAlign(7x7) features across [P2 visual features, 5-class seg probs,
    target-class mask probability, and mask boundary edge magnitude] to refine both box
    coordinates (closing the mAP@0.30 -> mAP@0.50/0.75 gap) and box confidence scores.
    """

    def __init__(
        self,
        vis_channels: int = 128,
        vis_proj_channels: int = 32,
        num_seg_classes: int = 5,
        roi_size: int = 7,
        expand_ratio: float = 1.15,
        max_delta_frac: float = 0.35,
        use_compact_fc: bool = False,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.roi_size = int(roi_size)
        self.expand_ratio = float(expand_ratio)
        self.max_delta_frac = float(max_delta_frac)
        self.use_compact_fc = bool(use_compact_fc)

        self.vis_proj = nn.Sequential(
            nn.Conv2d(vis_channels, vis_proj_channels, kernel_size=1, bias=False),
            _gn(vis_proj_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        # Input channels per RoI: vis_proj (32) + 5-class seg probs (5) + target-class prob (1) + fg edge (1)
        roi_in_ch = vis_proj_channels + num_seg_classes + 2
        if self.use_compact_fc:
            # Stride-2 second conv (7x7 -> 4x4) + AdaptiveAvgPool(2x2) + Dropout cuts FC params 12x to stop memorization
            self.conv = nn.Sequential(
                nn.Conv2d(roi_in_ch, 64, kernel_size=3, padding=1, bias=False),
                _gn(64, max_groups=8),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
                _gn(64, max_groups=8),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((2, 2)),
            )
            self.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(64 * 4, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout * 0.5),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(roi_in_ch, 64, kernel_size=3, padding=1, bias=False),
                _gn(64, max_groups=8),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
                _gn(64, max_groups=8),
                nn.ReLU(inplace=True),
            )
            self.fc = nn.Sequential(
                nn.Linear(64 * roi_size * roi_size, 128),
                nn.ReLU(inplace=True),
            )
        self.delta_head = nn.Linear(128, 4)
        self.iou_head = nn.Linear(128, 1)

        # Zero-init box deltas so epoch 0 preserves exact Stage-1 boxes cleanly
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.normal_(self.iou_head.weight, std=0.01)
        nn.init.zeros_(self.iou_head.bias)

    @staticmethod
    def _mask_edge_map(fg_prob: torch.Tensor) -> torch.Tensor:
        """Fast morphological gradient |max_pool - (-max_pool(-x))| highlighting silhouette edges."""
        dilated = F.max_pool2d(fg_prob, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool2d(-fg_prob, kernel_size=3, stride=1, padding=1)
        return (dilated - eroded).clamp(0.0, 1.0)

    def _expand_boxes(self, boxes: torch.Tensor, img_size: int) -> torch.Tensor:
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
        w = (boxes[:, 2] - boxes[:, 0]) * self.expand_ratio
        h = (boxes[:, 3] - boxes[:, 1]) * self.expand_ratio
        return torch.stack(
            [
                (cx - 0.5 * w).clamp(0.0, float(img_size)),
                (cy - 0.5 * h).clamp(0.0, float(img_size)),
                (cx + 0.5 * w).clamp(0.0, float(img_size)),
                (cy + 0.5 * h).clamp(0.0, float(img_size)),
            ],
            dim=-1,
        )

    def _apply_deltas(self, boxes: torch.Tensor, raw_deltas: torch.Tensor, img_size: int) -> torch.Tensor:
        w = (boxes[:, 2] - boxes[:, 0]).clamp(min=2.0)
        h = (boxes[:, 3] - boxes[:, 1]).clamp(min=2.0)
        d = torch.tanh(raw_deltas) * self.max_delta_frac
        x1 = (boxes[:, 0] + d[:, 0] * w).clamp(0.0, float(img_size))
        y1 = (boxes[:, 1] + d[:, 1] * h).clamp(0.0, float(img_size))
        x2 = (boxes[:, 2] + d[:, 2] * w).clamp(0.0, float(img_size))
        y2 = (boxes[:, 3] + d[:, 3] * h).clamp(0.0, float(img_size))
        # Enforce valid ordering x2 > x1 + 1, y2 > y1 + 1
        x1_s = torch.minimum(x1, x2 - 1.0).clamp(0.0, float(img_size) - 1.0)
        y1_s = torch.minimum(y1, y2 - 1.0).clamp(0.0, float(img_size) - 1.0)
        x2_s = torch.maximum(x2, x1_s + 1.0).clamp(1.0, float(img_size))
        y2_s = torch.maximum(y2, y1_s + 1.0).clamp(1.0, float(img_size))
        return torch.stack([x1_s, y1_s, x2_s, y2_s], dim=-1)

    def forward_rois(
        self,
        p2_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        boxes_list: list[torch.Tensor],
        labels_list: list[torch.Tensor],
        img_size: int = 320,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict (refined_boxes [M, 4], iou_logits [M]) for concatenated per-image proposal boxes."""
        device = p2_feat.device
        feat_h, feat_w = p2_feat.shape[-2:]
        spatial_scale = float(feat_w) / float(img_size)

        # Detach visual & segmentation trunk inputs so Stage-2 refiner never disrupts Stage-1/Seg training
        vis_low = self.vis_proj(p2_feat.detach().float())
        seg_probs_hi = F.softmax(seg_logits.detach().float(), dim=1)
        seg_probs_80 = F.interpolate(seg_probs_hi, size=(feat_h, feat_w), mode="bilinear", align_corners=False)
        fg_prob_80 = (1.0 - seg_probs_80[:, 0:1]).clamp(0.0, 1.0)
        edge_80 = self._mask_edge_map(fg_prob_80)
        shared_map = torch.cat([vis_low, seg_probs_80, edge_80], dim=1)  # [B, 32+5+1=38, 80, 80]

        roi_rows: list[torch.Tensor] = []
        orig_boxes_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        for b, (boxes, labels) in enumerate(zip(boxes_list, labels_list)):
            if boxes.numel() == 0:
                continue
            b_dev = boxes.to(device=device, dtype=torch.float32)
            l_dev = labels.to(device=device, dtype=torch.int64)
            exp_b = self._expand_boxes(b_dev, img_size)
            batch_col = torch.full((exp_b.shape[0], 1), float(b), device=device, dtype=torch.float32)
            roi_rows.append(torch.cat([batch_col, exp_b], dim=1))
            orig_boxes_all.append(b_dev)
            labels_all.append(l_dev)

        if not roi_rows:
            return (
                torch.zeros((0, 4), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32),
            )

        rois = torch.cat(roi_rows, dim=0)
        orig_boxes = torch.cat(orig_boxes_all, dim=0)
        labels_cat = torch.cat(labels_all, dim=0)

        pooled = roi_align(
            shared_map, rois, output_size=(self.roi_size, self.roi_size), spatial_scale=spatial_scale, aligned=True
        )  # [M, 38, 7, 7]

        # Extract the 1-channel class-specific mask slice for each box's predicted class
        seg_start = shared_map.shape[1] - 6  # index of seg_probs_80 channel 0 (bg)
        cls_ch = (labels_cat + 1).clamp(1, 4)
        idx_m = torch.arange(pooled.shape[0], device=device)
        target_mask = pooled[idx_m, seg_start + cls_ch].unsqueeze(1)  # [M, 1, 7, 7]

        x = torch.cat([pooled, target_mask], dim=1)  # [M, 39, 7, 7]
        h = self.fc(self.conv(x).flatten(1))
        raw_deltas = self.delta_head(h)
        iou_logits = self.iou_head(h).squeeze(-1)
        refined_boxes = self._apply_deltas(orig_boxes, raw_deltas, img_size)
        return refined_boxes, iou_logits

    def compute_training_loss(
        self,
        p2_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        stage1_preds: list[dict[str, torch.Tensor]],
        gt_boxes_list: list[torch.Tensor],
        gt_labels_list: list[torch.Tensor],
        img_size: int = 320,
    ) -> torch.Tensor:
        """Train Stage-2 MaskGuidedRoIRefiner on Stage-1 proposals + jittered GT boxes."""
        device = p2_feat.device
        prop_boxes_list: list[torch.Tensor] = []
        prop_labels_list: list[torch.Tensor] = []
        matched_gt_list: list[torch.Tensor] = []
        pos_mask_list: list[torch.Tensor] = []

        for pred, gt_b_cpu, gt_l_cpu in zip(stage1_preds, gt_boxes_list, gt_labels_list):
            gt_b = gt_b_cpu.to(device=device, dtype=torch.float32)
            gt_l = gt_l_cpu.to(device=device, dtype=torch.int64)

            cands_b = [pred["boxes"][:24].detach().to(device=device, dtype=torch.float32)]
            cands_l = [pred["labels"][:24].detach().to(device=device, dtype=torch.int64)]

            # Add 2 jittered copies of every GT box so the refiner gets dense boundary-correction signal from epoch 1
            if gt_b.numel() > 0:
                gw = (gt_b[:, 2] - gt_b[:, 0]).clamp(min=4.0)
                gh = (gt_b[:, 3] - gt_b[:, 1]).clamp(min=4.0)
                for _ in range(2):
                    noise = (torch.rand_like(gt_b) * 2.0 - 1.0) * 0.14
                    jb = torch.stack(
                        [
                            (gt_b[:, 0] + noise[:, 0] * gw).clamp(0.0, float(img_size) - 2.0),
                            (gt_b[:, 1] + noise[:, 1] * gh).clamp(0.0, float(img_size) - 2.0),
                            (gt_b[:, 2] + noise[:, 2] * gw).clamp(2.0, float(img_size)),
                            (gt_b[:, 3] + noise[:, 3] * gh).clamp(2.0, float(img_size)),
                        ],
                        dim=-1,
                    )
                    valid = (jb[:, 2] > jb[:, 0] + 2.0) & (jb[:, 3] > jb[:, 1] + 2.0)
                    if valid.any():
                        cands_b.append(jb[valid])
                        cands_l.append(gt_l[valid])

            pb = torch.cat(cands_b, dim=0)
            pl = torch.cat(cands_l, dim=0)
            if pb.numel() == 0:
                prop_boxes_list.append(pb)
                prop_labels_list.append(pl)
                continue

            prop_boxes_list.append(pb)
            prop_labels_list.append(pl)

            if gt_b.numel() == 0:
                matched_gt_list.append(torch.zeros_like(pb))
                pos_mask_list.append(torch.zeros((pb.shape[0],), device=device, dtype=torch.bool))
            else:
                ious = box_iou(pb, gt_b)  # [P, G]
                # Require same class match for positive refinement supervision
                same_cls = pl.unsqueeze(1) == gt_l.unsqueeze(0)
                ious_cls = torch.where(same_cls, ious, torch.full_like(ious, -1.0))
                max_iou, best_gt = ious_cls.max(dim=1)
                is_pos = max_iou >= 0.30
                matched_gt_list.append(gt_b[best_gt])
                pos_mask_list.append(is_pos)

        refined_boxes, iou_logits = self.forward_rois(
            p2_feat, seg_logits, prop_boxes_list, prop_labels_list, img_size=img_size
        )
        if refined_boxes.numel() == 0:
            return p2_feat.sum() * 0.0

        matched_gt = torch.cat(matched_gt_list, dim=0)
        is_pos = torch.cat(pos_mask_list, dim=0)

        iou_targets = torch.zeros_like(iou_logits)
        if is_pos.any():
            pos_ref = refined_boxes[is_pos]
            pos_gt = matched_gt[is_pos]
            # Pairwise GIoU loss on positives
            giou_diag = torch.diag(generalized_box_iou(pos_ref, pos_gt))
            loss_box = (1.0 - giou_diag).mean()

            with torch.no_grad():
                ref_iou = torch.diag(box_iou(pos_ref, pos_gt)).clamp(0.0, 1.0)
            iou_targets[is_pos] = ref_iou
        else:
            loss_box = refined_boxes.sum() * 0.0

        loss_iou = F.binary_cross_entropy_with_logits(iou_logits, iou_targets)
        return loss_box + loss_iou

    @torch.no_grad()
    def refine_predictions(
        self,
        p2_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        stage1_preds: list[dict[str, torch.Tensor]],
        img_size: int = 320,
        nms_iou_thresh: float = 0.55,
        max_dets_per_img: int = 100,
        ref_score_weight: float = 0.30,
    ) -> list[dict[str, torch.Tensor]]:
        """Apply learned Stage-2 box + confidence refinement to decoded Stage-1 predictions."""
        boxes_list = [p["boxes"] for p in stage1_preds]
        labels_list = [p["labels"] for p in stage1_preds]
        counts = [len(b) for b in boxes_list]

        refined_all, iou_logits_all = self.forward_rois(
            p2_feat, seg_logits, boxes_list, labels_list, img_size=img_size
        )
        q_ref_all = iou_logits_all.sigmoid()

        out_preds: list[dict[str, torch.Tensor]] = []
        offset = 0
        for pred, n in zip(stage1_preds, counts):
            if n == 0:
                out_preds.append(pred)
                continue
            r_boxes = refined_all[offset : offset + n]
            q_ref = q_ref_all[offset : offset + n]
            offset += n

            s1 = pred["scores"].to(device=q_ref.device, dtype=torch.float32).clamp(min=1e-6)
            combined_scores = (s1 ** (1.0 - ref_score_weight)) * (q_ref.clamp(min=1e-4) ** ref_score_weight)
            labels = pred["labels"].to(device=q_ref.device)

            keep = batched_nms(r_boxes, combined_scores, labels, nms_iou_thresh)
            keep = keep[:max_dets_per_img]
            out_preds.append(
                {
                    "boxes": r_boxes[keep],
                    "scores": combined_scores[keep],
                    "labels": labels[keep],
                }
            )
        return out_preds


class MaskProjBoxRefiner(nn.Module):
    """Parameter-Efficient 1D Mask-Projection & Multi-Ring Boundary Contrast Box Refiner (SegMask -> Det).

    Mathematically dual to BoxInst's 1D Box->Mask projection (CVPR 2021) and aligned with ALLNet TCR
    (CVPR 2026): replaces over-parameterized 518K visual RoI FC heads with ~4.3K pure geometric
    parameters operating on high-resolution (160x160) segmentation probability maps.

    Inside each 1.25x-expanded candidate box mapped onto a 10x10 RoIAlign grid:
      - Indices [1:9, 1:9] correspond identically to the original Stage-1 box (8/10 = 1/1.25).
      - Border strips (index 0 and 9 along x/y) capture the exact outer 12.5% boundary ring.
      - 1D horizontal & vertical max/mean mask projections (40 dims) + 12 physical ring, class-purity,
        and box-geometry descriptors feed a zero-initialized MLP predicting (dx1, dy1, dx2, dy2, iou).
    """

    def __init__(
        self,
        num_seg_classes: int = 5,
        roi_size: int = 10,
        expand_ratio: float = 1.25,
        max_delta_frac: float = 0.22,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_seg_classes = int(num_seg_classes)
        self.roi_size = int(roi_size)
        self.expand_ratio = float(expand_ratio)
        self.max_delta_frac = float(max_delta_frac)

        feat_dim = 4 * self.roi_size + 12  # 40 (1D x/y max+mean proj) + 12 physical ring/box stats = 52
        self.mlp = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 48),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(48, 32),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(32, 4)
        self.iou_head = nn.Linear(32, 1)

        # Zero-init box deltas so training starts at exact Stage-1 coordinates without degradation
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.normal_(self.iou_head.weight, std=0.01)
        nn.init.zeros_(self.iou_head.bias)

    def _expand_boxes(self, boxes: torch.Tensor, img_size: int) -> torch.Tensor:
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
        w = (boxes[:, 2] - boxes[:, 0]) * self.expand_ratio
        h = (boxes[:, 3] - boxes[:, 1]) * self.expand_ratio
        return torch.stack(
            [
                (cx - 0.5 * w).clamp(0.0, float(img_size)),
                (cy - 0.5 * h).clamp(0.0, float(img_size)),
                (cx + 0.5 * w).clamp(0.0, float(img_size)),
                (cy + 0.5 * h).clamp(0.0, float(img_size)),
            ],
            dim=-1,
        )

    def _apply_deltas(self, boxes: torch.Tensor, raw_deltas: torch.Tensor, img_size: int) -> torch.Tensor:
        w = (boxes[:, 2] - boxes[:, 0]).clamp(min=2.0)
        h = (boxes[:, 3] - boxes[:, 1]).clamp(min=2.0)
        d = torch.tanh(raw_deltas) * self.max_delta_frac
        x1 = (boxes[:, 0] + d[:, 0] * w).clamp(0.0, float(img_size))
        y1 = (boxes[:, 1] + d[:, 1] * h).clamp(0.0, float(img_size))
        x2 = (boxes[:, 2] + d[:, 2] * w).clamp(0.0, float(img_size))
        y2 = (boxes[:, 3] + d[:, 3] * h).clamp(0.0, float(img_size))
        x1_s = torch.minimum(x1, x2 - 1.0).clamp(0.0, float(img_size) - 1.0)
        y1_s = torch.minimum(y1, y2 - 1.0).clamp(0.0, float(img_size) - 1.0)
        x2_s = torch.maximum(x2, x1_s + 1.0).clamp(1.0, float(img_size))
        y2_s = torch.maximum(y2, y1_s + 1.0).clamp(1.0, float(img_size))
        return torch.stack([x1_s, y1_s, x2_s, y2_s], dim=-1)

    def forward_rois(
        self,
        seg_logits: torch.Tensor,
        boxes_list: list[torch.Tensor],
        labels_list: list[torch.Tensor],
        scores_list: list[torch.Tensor],
        img_size: int = 320,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract 1D mask projections + multi-ring boundary stats and predict (refined_boxes, iou_logits)."""
        device = seg_logits.device
        # Operate on 160x160 (4x higher spatial resolution than 80x80) with detached seg probabilities
        seg_probs_hi = F.softmax(seg_logits.detach().float(), dim=1)
        map_sz = max(img_size // 2, 80)
        seg_probs = F.interpolate(seg_probs_hi, size=(map_sz, map_sz), mode="bilinear", align_corners=False)
        spatial_scale = float(map_sz) / float(img_size)

        roi_rows: list[torch.Tensor] = []
        orig_boxes_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        scores_all: list[torch.Tensor] = []
        for b, (boxes, labels, scores) in enumerate(zip(boxes_list, labels_list, scores_list)):
            if boxes.numel() == 0:
                continue
            b_dev = boxes.to(device=device, dtype=torch.float32)
            l_dev = labels.to(device=device, dtype=torch.int64)
            s_dev = scores.to(device=device, dtype=torch.float32)
            exp_b = self._expand_boxes(b_dev, img_size)
            batch_col = torch.full((exp_b.shape[0], 1), float(b), device=device, dtype=torch.float32)
            roi_rows.append(torch.cat([batch_col, exp_b], dim=1))
            orig_boxes_all.append(b_dev)
            labels_all.append(l_dev)
            scores_all.append(s_dev)

        if not roi_rows:
            return (
                torch.zeros((0, 4), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.float32),
            )

        rois = torch.cat(roi_rows, dim=0)
        orig_boxes = torch.cat(orig_boxes_all, dim=0)
        labels_cat = torch.cat(labels_all, dim=0)
        scores_cat = torch.cat(scores_all, dim=0)

        pooled = roi_align(
            seg_probs, rois, output_size=(self.roi_size, self.roi_size), spatial_scale=spatial_scale, aligned=True
        )  # [M, 5, 10, 10]

        idx_m = torch.arange(pooled.shape[0], device=device)
        cls_ch = (labels_cat + 1).clamp(1, self.num_seg_classes - 1)
        m_cls = pooled[idx_m, cls_ch]  # [M, 10, 10]
        m_bg = pooled[:, 0]  # [M, 10, 10]
        m_other = (1.0 - m_bg - m_cls).clamp(0.0, 1.0)  # [M, 10, 10]

        # 1D Horizontal & Vertical Mask Projections (dual of BoxInst 1D projection)
        proj_x_max = m_cls.max(dim=1).values   # [M, 10]
        proj_y_max = m_cls.max(dim=2).values   # [M, 10]
        proj_x_mean = m_cls.mean(dim=1)        # [M, 10]
        proj_y_mean = m_cls.mean(dim=2)        # [M, 10]

        # Exact inner box [1:-1, 1:-1] and 4 outer boundary rings
        inner_cls = m_cls[:, 1:-1, 1:-1]
        inner_other = m_other[:, 1:-1, 1:-1]
        inner_bg = m_bg[:, 1:-1, 1:-1]

        inner_cls_mean = inner_cls.mean(dim=(1, 2))
        inner_cls_max = inner_cls.amax(dim=(1, 2))
        inner_other_mean = inner_other.mean(dim=(1, 2))
        inner_bg_mean = inner_bg.mean(dim=(1, 2))

        ring_left = m_cls[:, 1:-1, 0].mean(dim=1)
        ring_right = m_cls[:, 1:-1, -1].mean(dim=1)
        ring_top = m_cls[:, 0, 1:-1].mean(dim=1)
        ring_bot = m_cls[:, -1, 1:-1].mean(dim=1)

        bw = (orig_boxes[:, 2] - orig_boxes[:, 0]).clamp(min=1.0)
        bh = (orig_boxes[:, 3] - orig_boxes[:, 1]).clamp(min=1.0)
        w_norm = bw / float(img_size)
        h_norm = bh / float(img_size)
        log_ar = torch.log((bw + 1.0) / (bh + 1.0))

        scalars = torch.stack(
            [
                inner_cls_mean,
                inner_cls_max,
                inner_other_mean,
                inner_bg_mean,
                ring_left,
                ring_right,
                ring_top,
                ring_bot,
                scores_cat.clamp(0.0, 1.0),
                w_norm,
                h_norm,
                log_ar,
            ],
            dim=1,
        )  # [M, 12]

        feats = torch.cat([proj_x_max, proj_y_max, proj_x_mean, proj_y_mean, scalars], dim=1)  # [M, 52]
        h = self.mlp(feats)
        raw_deltas = self.delta_head(h)
        iou_logits = self.iou_head(h).squeeze(-1)
        refined_boxes = self._apply_deltas(orig_boxes, raw_deltas, img_size)
        return refined_boxes, iou_logits

    def compute_training_loss(
        self,
        p2_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        stage1_preds: list[dict[str, torch.Tensor]],
        gt_boxes_list: list[torch.Tensor],
        gt_labels_list: list[torch.Tensor],
        img_size: int = 320,
    ) -> torch.Tensor:
        """Train 1D Mask-Projection Refiner on Stage-1 proposals + multi-scale jittered GT boxes."""
        del p2_feat  # Pure mask-geometry refiner; zero visual memorization
        device = seg_logits.device
        prop_boxes_list: list[torch.Tensor] = []
        prop_labels_list: list[torch.Tensor] = []
        prop_scores_list: list[torch.Tensor] = []
        matched_gt_list: list[torch.Tensor] = []
        pos_reg_list: list[torch.Tensor] = []
        pos_iou_list: list[torch.Tensor] = []

        for pred, gt_b_cpu, gt_l_cpu in zip(stage1_preds, gt_boxes_list, gt_labels_list):
            gt_b = gt_b_cpu.to(device=device, dtype=torch.float32)
            gt_l = gt_l_cpu.to(device=device, dtype=torch.int64)

            cands_b = [pred["boxes"][:24].detach().to(device=device, dtype=torch.float32)]
            cands_l = [pred["labels"][:24].detach().to(device=device, dtype=torch.int64)]
            cands_s = [pred["scores"][:24].detach().to(device=device, dtype=torch.float32)]

            # Multi-scale GT jitter (tight +/-5% for mAP@0.75 + medium +/-12% + wide +/-20% for mAP@0.50)
            if gt_b.numel() > 0:
                gw = (gt_b[:, 2] - gt_b[:, 0]).clamp(min=4.0)
                gh = (gt_b[:, 3] - gt_b[:, 1]).clamp(min=4.0)
                for scale in (0.05, 0.12, 0.20):
                    noise = (torch.rand_like(gt_b) * 2.0 - 1.0) * scale
                    jb = torch.stack(
                        [
                            (gt_b[:, 0] + noise[:, 0] * gw).clamp(0.0, float(img_size) - 2.0),
                            (gt_b[:, 1] + noise[:, 1] * gh).clamp(0.0, float(img_size) - 2.0),
                            (gt_b[:, 2] + noise[:, 2] * gw).clamp(2.0, float(img_size)),
                            (gt_b[:, 3] + noise[:, 3] * gh).clamp(2.0, float(img_size)),
                        ],
                        dim=-1,
                    )
                    valid = (jb[:, 2] > jb[:, 0] + 2.0) & (jb[:, 3] > jb[:, 1] + 2.0)
                    if valid.any():
                        cands_b.append(jb[valid])
                        cands_l.append(gt_l[valid])
                        synth_s = torch.empty((int(valid.sum().item()),), device=device).uniform_(0.35, 0.90)
                        cands_s.append(synth_s)

            pb = torch.cat(cands_b, dim=0)
            pl = torch.cat(cands_l, dim=0)
            ps = torch.cat(cands_s, dim=0)
            prop_boxes_list.append(pb)
            prop_labels_list.append(pl)
            prop_scores_list.append(ps)
            if pb.numel() == 0:
                continue

            if gt_b.numel() == 0:
                matched_gt_list.append(torch.zeros_like(pb))
                pos_reg_list.append(torch.zeros((pb.shape[0],), device=device, dtype=torch.bool))
                pos_iou_list.append(torch.zeros((pb.shape[0],), device=device, dtype=torch.bool))
            else:
                ious = box_iou(pb, gt_b)
                same_cls = pl.unsqueeze(1) == gt_l.unsqueeze(0)
                ious_cls = torch.where(same_cls, ious, torch.full_like(ious, -1.0))
                max_iou, best_gt = ious_cls.max(dim=1)
                matched_gt_list.append(gt_b[best_gt])
                pos_reg_list.append(max_iou >= 0.40)
                pos_iou_list.append(max_iou >= 0.30)

        refined_boxes, iou_logits = self.forward_rois(
            seg_logits, prop_boxes_list, prop_labels_list, prop_scores_list, img_size=img_size
        )
        if refined_boxes.numel() == 0:
            return seg_logits.sum() * 0.0

        matched_gt = torch.cat(matched_gt_list, dim=0)
        is_pos_reg = torch.cat(pos_reg_list, dim=0)
        is_pos_iou = torch.cat(pos_iou_list, dim=0)

        if is_pos_reg.any():
            pos_ref = refined_boxes[is_pos_reg]
            pos_gt = matched_gt[is_pos_reg]
            giou_diag = torch.diag(generalized_box_iou(pos_ref, pos_gt))
            loss_giou = (1.0 - giou_diag).mean()
            loss_l1 = F.smooth_l1_loss(pos_ref / float(img_size), pos_gt / float(img_size), beta=0.05)
            loss_box = loss_giou + 2.0 * loss_l1
        else:
            loss_box = refined_boxes.sum() * 0.0

        iou_targets = torch.zeros_like(iou_logits)
        if is_pos_iou.any():
            with torch.no_grad():
                ref_iou = torch.diag(box_iou(refined_boxes[is_pos_iou], matched_gt[is_pos_iou])).clamp(0.0, 1.0)
            iou_targets[is_pos_iou] = ref_iou

        loss_iou = F.binary_cross_entropy_with_logits(iou_logits, iou_targets)
        return loss_box + loss_iou

    @torch.no_grad()
    def refine_predictions(
        self,
        p2_feat: torch.Tensor,
        seg_logits: torch.Tensor,
        stage1_preds: list[dict[str, torch.Tensor]],
        img_size: int = 320,
        nms_iou_thresh: float = 0.55,
        max_dets_per_img: int = 100,
        ref_score_weight: float = 0.25,
    ) -> list[dict[str, torch.Tensor]]:
        """Refine Stage-1 boxes and confidence scores using 1D mask projections & ring contrast."""
        del p2_feat
        boxes_list = [p["boxes"] for p in stage1_preds]
        labels_list = [p["labels"] for p in stage1_preds]
        scores_list = [p["scores"] for p in stage1_preds]
        counts = [len(b) for b in boxes_list]

        refined_all, iou_logits_all = self.forward_rois(
            seg_logits, boxes_list, labels_list, scores_list, img_size=img_size
        )
        q_ref_all = iou_logits_all.sigmoid()

        out_preds: list[dict[str, torch.Tensor]] = []
        offset = 0
        for pred, n in zip(stage1_preds, counts):
            if n == 0:
                out_preds.append(pred)
                continue
            r_boxes = refined_all[offset : offset + n]
            q_ref = q_ref_all[offset : offset + n]
            offset += n

            s1 = pred["scores"].to(device=q_ref.device, dtype=torch.float32).clamp(min=1e-6)
            combined_scores = (s1 ** (1.0 - ref_score_weight)) * (q_ref.clamp(min=1e-4) ** ref_score_weight)
            labels = pred["labels"].to(device=q_ref.device)

            keep = batched_nms(r_boxes, combined_scores, labels, nms_iou_thresh)
            keep = keep[:max_dets_per_img]
            out_preds.append(
                {
                    "boxes": r_boxes[keep],
                    "scores": combined_scores[keep],
                    "labels": labels[keep],
                }
            )
        return out_preds
