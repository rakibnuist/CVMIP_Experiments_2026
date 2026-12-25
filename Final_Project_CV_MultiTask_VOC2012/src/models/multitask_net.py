"""Unified Multi-Task Detection & Semantic Segmentation Network (v4 — Stage-2 DetBoxSeg + MaskRoI Refiners)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbone import ResNetBackbone
from src.models.det_head import FCOSDetectionHead
from src.models.fpn import DetFPN2345, DetFPN345, SharedFPN2345
from src.models.fusion import DetToSegBridge, SegToDetBridge, TaskResidualAdapter
from src.models.refiners import (
    DetBoxSegRefiner,
    MaskGuidedRoIRefiner,
    MaskProjBoxRefiner,
    rasterize_det_box_attention,
)
from src.models.seg_head import IndependentSegDecoder, SegmentationHead, SharedFPNSegDecoder


class MultiTaskVehicleNet(nn.Module):
    """Configurable multi-task architecture covering single-task, joint baseline, and joint improved v3/v4."""

    def __init__(
        self,
        task_mode: str = "joint",
        backbone: str = "resnet34",
        pretrained: bool = True,
        fpn_channels: int = 128,
        bridge_channels: int = 32,
        num_det_classes: int = 4,
        num_seg_classes: int = 5,
        det_num_convs: int = 2,
        seg_dropout: float = 0.1,
        use_shared_fpn: bool = False,
        use_cross_task_fusion: bool = False,
        use_task_adapters: bool = False,
        use_c3_adapter: bool = False,
        use_spatial_channel_adapters: bool = False,
        use_det_box_seg_refiner: bool = False,
        use_mask_roi_refiner: bool = False,
        use_compact_roi_fc: bool = False,
        roi_refiner_type: str = "conv_fc",
        use_ppm: bool = True,
        use_c1_skip: bool = True,
        use_qfl: bool = True,
        det_strides: tuple[int, ...] = (4, 8, 16, 32),
    ) -> None:
        super().__init__()
        if task_mode not in ("det_only", "seg_only", "joint"):
            raise ValueError(f"Unsupported task_mode: {task_mode}")

        self.task_mode = task_mode
        self.num_det_classes = num_det_classes
        self.use_det = task_mode in ("det_only", "joint")
        self.use_seg = task_mode in ("seg_only", "joint")
        self.use_shared_fpn = bool(use_shared_fpn) and (task_mode == "joint")
        self.use_cross_task_fusion = bool(use_cross_task_fusion) and (task_mode == "joint")
        self.use_task_adapters = bool(use_task_adapters) and (task_mode == "joint") and (not self.use_shared_fpn)
        self.use_c3_adapter = bool(use_c3_adapter) and self.use_task_adapters
        self.use_det_box_seg_refiner = bool(use_det_box_seg_refiner) and self.use_cross_task_fusion
        self.use_mask_roi_refiner = bool(use_mask_roi_refiner) and (task_mode == "joint")
        self.det_strides = tuple(det_strides)
        self.use_p2 = (4 in self.det_strides)

        self.encoder = ResNetBackbone(arch=backbone, pretrained=pretrained)
        c2, c3, c4, c5 = self.encoder.out_channels

        if self.use_task_adapters:
            sc = bool(use_spatial_channel_adapters)
            self.det_c3_adapter: nn.Module | None = TaskResidualAdapter(c3, use_spatial_channel=sc) if self.use_c3_adapter else None
            self.seg_c3_adapter: nn.Module | None = TaskResidualAdapter(c3, use_spatial_channel=sc) if self.use_c3_adapter else None
            self.det_c4_adapter: nn.Module | None = TaskResidualAdapter(c4, use_spatial_channel=sc)
            self.det_c5_adapter: nn.Module | None = TaskResidualAdapter(c5, use_spatial_channel=sc)
            self.seg_c4_adapter: nn.Module | None = TaskResidualAdapter(c4, use_spatial_channel=sc)
            self.seg_c5_adapter: nn.Module | None = TaskResidualAdapter(c5, use_spatial_channel=sc)
        else:
            self.det_c3_adapter = None
            self.seg_c3_adapter = None
            self.det_c4_adapter = None
            self.det_c5_adapter = None
            self.seg_c4_adapter = None
            self.seg_c5_adapter = None

        if self.use_shared_fpn:
            self.shared_fpn: nn.Module | None = SharedFPN2345(in_channels=(c2, c3, c4, c5), out_channels=fpn_channels)
            self.det_fpn: nn.Module | None = None
            self.seg_decoder: nn.Module | None = SharedFPNSegDecoder(fpn_channels=fpn_channels)
        else:
            self.shared_fpn = None
            if self.use_det:
                self.det_fpn = (
                    DetFPN2345(in_channels=(c2, c3, c4, c5), out_channels=fpn_channels)
                    if self.use_p2
                    else DetFPN345(in_channels=(c3, c4, c5), out_channels=fpn_channels)
                )
            else:
                self.det_fpn = None
            self.seg_decoder = (
                IndependentSegDecoder(in_channels=(c2, c3, c4, c5), decoder_channels=fpn_channels, use_ppm=use_ppm)
                if self.use_seg
                else None
            )

        self.det_head = (
            FCOSDetectionHead(
                in_channels=fpn_channels,
                num_classes=num_det_classes,
                num_convs=det_num_convs,
                strides=self.det_strides,
                use_qfl=use_qfl,
            )
            if self.use_det
            else None
        )
        self.seg_head = (
            SegmentationHead(
                in_channels=fpn_channels,
                num_classes=num_seg_classes,
                dropout=seg_dropout,
                use_c1_skip=use_c1_skip,
                c1_channels=self.encoder.c1_channels,
            )
            if self.use_seg
            else None
        )

        if self.use_cross_task_fusion:
            self.seg_aux_probe: nn.Module | None = nn.Conv2d(fpn_channels, num_seg_classes, kernel_size=1)
            self.seg_to_det: nn.Module | None = SegToDetBridge(
                channels=fpn_channels,
                num_seg_classes=num_seg_classes,
                bridge_channels=bridge_channels,
                num_levels=len(self.det_strides),
            )
            self.det_to_seg: nn.Module | None = DetToSegBridge(
                channels=fpn_channels,
                num_det_classes=num_det_classes,
                bridge_channels=bridge_channels,
                num_source_levels=min(3, len(self.det_strides)),
            )
        else:
            self.seg_aux_probe = None
            self.seg_to_det = None
            self.det_to_seg = None

        self.det_box_seg_refiner: DetBoxSegRefiner | None = (
            DetBoxSegRefiner(
                seg_channels=fpn_channels,
                num_det_classes=num_det_classes,
                num_seg_classes=num_seg_classes,
                mid_channels=64,
            )
            if self.use_det_box_seg_refiner
            else None
        )
        if self.use_mask_roi_refiner:
            if roi_refiner_type == "mask_proj":
                self.roi_refiner: MaskGuidedRoIRefiner | MaskProjBoxRefiner | None = MaskProjBoxRefiner(
                    num_seg_classes=num_seg_classes,
                    roi_size=10,
                    expand_ratio=1.25,
                    max_delta_frac=0.22,
                    dropout=0.15,
                )
            else:
                self.roi_refiner = MaskGuidedRoIRefiner(
                    vis_channels=fpn_channels,
                    vis_proj_channels=32,
                    num_seg_classes=num_seg_classes,
                    roi_size=7,
                    use_compact_fc=use_compact_roi_fc,
                )
        else:
            self.roi_refiner = None

    def _select_det_levels(self, p_feats: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        if self.use_p2:
            return [p_feats["p2"], p_feats["p3"], p_feats["p4"], p_feats["p5"]]
        return [p_feats["p3"], p_feats["p4"], p_feats["p5"]]

    def forward(self, images: torch.Tensor) -> dict[str, Any]:
        h, w = images.shape[-2:]
        enc_feats = self.encoder(images)
        c1_feat = enc_feats["c1"]
        outputs: dict[str, Any] = {}

        if self.use_shared_fpn:
            assert self.shared_fpn is not None and self.seg_decoder is not None
            assert self.det_head is not None and self.seg_head is not None
            p_feats = self.shared_fpn(enc_feats)
            det_pyramid = self._select_det_levels(p_feats)
            seg_feat = self.seg_decoder(p_feats)

            if self.use_cross_task_fusion:
                assert self.seg_aux_probe is not None and self.seg_to_det is not None and self.det_to_seg is not None
                aux_logits_80 = self.seg_aux_probe(seg_feat.detach())
                aux_probs_80 = F.softmax(aux_logits_80.float(), dim=1).to(dtype=seg_feat.dtype)
                outputs["seg_aux"] = F.interpolate(aux_logits_80, size=(h, w), mode="bilinear", align_corners=False)

                det_pyramid = self.seg_to_det(seg_feat, aux_probs_80, det_pyramid)
                det_out = self.det_head(det_pyramid, return_tower_feats=True)
                seg_feat = self.det_to_seg(seg_feat, det_out)
                det_out.pop("cls_feats", None)
            else:
                det_out = self.det_head(det_pyramid, return_tower_feats=False)

            outputs["det"] = det_out
            outputs["seg"] = self.seg_head(seg_feat, output_size=(h, w), c1_feat=c1_feat)
            if self.roi_refiner is not None:
                outputs["p2_feat"] = det_pyramid[0]
            return outputs

        det_enc_feats = enc_feats
        seg_enc_feats = enc_feats
        if self.use_task_adapters:
            assert (
                self.det_c4_adapter is not None
                and self.det_c5_adapter is not None
                and self.seg_c4_adapter is not None
                and self.seg_c5_adapter is not None
            )
            det_c3 = self.det_c3_adapter(enc_feats["c3"]) if self.det_c3_adapter is not None else enc_feats["c3"]
            seg_c3 = self.seg_c3_adapter(enc_feats["c3"]) if self.seg_c3_adapter is not None else enc_feats["c3"]
            det_enc_feats = {
                "c1": c1_feat,
                "c2": enc_feats["c2"],
                "c3": det_c3,
                "c4": self.det_c4_adapter(enc_feats["c4"]),
                "c5": self.det_c5_adapter(enc_feats["c5"]),
            }
            seg_enc_feats = {
                "c1": c1_feat,
                "c2": enc_feats["c2"],
                "c3": seg_c3,
                "c4": self.seg_c4_adapter(enc_feats["c4"]),
                "c5": self.seg_c5_adapter(enc_feats["c5"]),
            }

        if self.use_cross_task_fusion:
            assert (
                self.det_fpn is not None
                and self.seg_decoder is not None
                and self.det_head is not None
                and self.seg_head is not None
                and self.seg_aux_probe is not None
                and self.seg_to_det is not None
                and self.det_to_seg is not None
            )
            det_p = self.det_fpn(det_enc_feats)
            det_pyramid = self._select_det_levels(det_p)
            seg_feat = self.seg_decoder(seg_enc_feats)

            # Detached coarse 80x80 seg probe supplies calibrated 5-class probabilities for Seg->Det
            aux_logits_80 = self.seg_aux_probe(seg_feat.detach())
            aux_probs_80 = F.softmax(aux_logits_80.float(), dim=1).to(dtype=seg_feat.dtype)
            outputs["seg_aux"] = F.interpolate(aux_logits_80, size=(h, w), mode="bilinear", align_corners=False)

            det_pyramid = self.seg_to_det(seg_feat, aux_probs_80, det_pyramid)
            det_out = self.det_head(det_pyramid, return_tower_feats=True)
            seg_feat = self.det_to_seg(seg_feat, det_out)
            det_out.pop("cls_feats", None)

            # Optional explicit Detection-Box-Guided Dilated Segmentation Refiner (DetBox -> Seg)
            box_map_80: torch.Tensor | None = None
            if self.det_box_seg_refiner is not None:
                stage1_boxes_for_seg = self.det_head.decode(
                    det_out, img_size=h, score_thresh=0.15, nms_iou_thresh=0.5, max_dets_per_img=20
                )
                box_map_80 = rasterize_det_box_attention(
                    stage1_boxes_for_seg,
                    out_h=seg_feat.shape[-2],
                    out_w=seg_feat.shape[-1],
                    img_size=h,
                    num_det_classes=self.num_det_classes,
                    device=images.device,
                    score_thresh=0.15,
                    max_boxes=20,
                    expand_cells=1,
                )
                seg_feat = self.det_box_seg_refiner.refine_features(seg_feat, aux_probs_80, box_map_80)

            seg_logits = self.seg_head(seg_feat, output_size=(h, w), c1_feat=c1_feat)
            if self.det_box_seg_refiner is not None and box_map_80 is not None:
                seg_logits = self.det_box_seg_refiner.modulate_logits(seg_logits, box_map_80)

            outputs["det"] = det_out
            outputs["seg"] = seg_logits
            if self.roi_refiner is not None:
                outputs["p2_feat"] = det_pyramid[0]
            return outputs

        if self.use_det:
            assert self.det_fpn is not None and self.det_head is not None
            det_p = self.det_fpn(det_enc_feats)
            det_pyr = self._select_det_levels(det_p)
            outputs["det"] = self.det_head(det_pyr, return_tower_feats=False)
            if self.roi_refiner is not None:
                outputs["p2_feat"] = det_pyr[0]

        if self.use_seg:
            assert self.seg_decoder is not None and self.seg_head is not None
            seg_feat = self.seg_decoder(seg_enc_feats)
            outputs["seg"] = self.seg_head(seg_feat, output_size=(h, w), c1_feat=c1_feat)

        return outputs

    def shared_parameters(self) -> list[nn.Parameter]:
        params = [p for p in self.encoder.parameters() if p.requires_grad]
        if self.shared_fpn is not None:
            params.extend(p for p in self.shared_fpn.parameters() if p.requires_grad)
        return params

    def encoder_stage_parameters(self) -> dict[str, list[nn.Parameter]]:
        return self.encoder.stage_parameter_groups()

    def optimizer_param_groups(self, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict[str, Any]]:
        enc_params = [p for p in self.encoder.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        head_params = [p for p in self.parameters() if p.requires_grad and id(p) not in enc_ids]
        return [
            {"params": enc_params, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr, "weight_decay": weight_decay},
        ]

    def count_parameters(self) -> dict[str, int]:
        def _n(mod: nn.Module | None) -> int:
            return sum(p.numel() for p in mod.parameters()) if mod is not None else 0

        return {
            "total": _n(self),
            "encoder": _n(self.encoder),
            "shared_fpn": _n(self.shared_fpn),
            "task_adapters": (
                _n(self.det_c3_adapter)
                + _n(self.seg_c3_adapter)
                + _n(self.det_c4_adapter)
                + _n(self.det_c5_adapter)
                + _n(self.seg_c4_adapter)
                + _n(self.seg_c5_adapter)
            ),
            "det_branch": _n(self.det_fpn) + _n(self.det_head),
            "seg_branch": _n(self.seg_decoder) + _n(self.seg_head),
            "bi_ctff_bridges": _n(self.seg_aux_probe) + _n(self.seg_to_det) + _n(self.det_to_seg),
            "stage2_refiners": _n(self.det_box_seg_refiner) + _n(self.roi_refiner),
        }


def build_model_from_config(cfg: dict[str, Any]) -> MultiTaskVehicleNet:
    m = cfg["model"]
    return MultiTaskVehicleNet(
        task_mode=cfg["task_mode"],
        backbone=m.get("backbone", "resnet34"),
        pretrained=bool(m.get("pretrained", True)),
        fpn_channels=int(m.get("fpn_channels", 128)),
        bridge_channels=int(m.get("bridge_channels", 32)),
        num_det_classes=int(m.get("num_det_classes", 4)),
        num_seg_classes=int(m.get("num_seg_classes", 5)),
        det_num_convs=int(m.get("det_num_convs", 2)),
        seg_dropout=float(m.get("seg_dropout", 0.1)),
        use_shared_fpn=bool(m.get("use_shared_fpn", False)),
        use_cross_task_fusion=bool(m.get("use_cross_task_fusion", False)),
        use_task_adapters=bool(m.get("use_task_adapters", False)),
        use_c3_adapter=bool(m.get("use_c3_adapter", False)),
        use_spatial_channel_adapters=bool(m.get("use_spatial_channel_adapters", False)),
        use_det_box_seg_refiner=bool(m.get("use_det_box_seg_refiner", False)),
        use_mask_roi_refiner=bool(m.get("use_mask_roi_refiner", False)),
        use_compact_roi_fc=bool(m.get("use_compact_roi_fc", False)),
        roi_refiner_type=str(m.get("roi_refiner_type", "conv_fc")),
        use_ppm=bool(m.get("use_ppm", True)),
        use_c1_skip=bool(m.get("use_c1_skip", True)),
        use_qfl=bool(m.get("use_qfl", True)),
        det_strides=tuple(m.get("det_strides", [4, 8, 16, 32])),
    )
