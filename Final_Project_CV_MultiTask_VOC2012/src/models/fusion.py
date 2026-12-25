"""C4/C5 Task-Specific Residual Adapters and Probability-Enhanced Bridge Bi-CTFF v2.

Inspired by BridgeNet (IEEE TPAMI 2025), DR-MGF (IEEE TPAMI 2025), and DeGMix (IEEE TCSVT 2026):
- TaskResidualAdapter decouples conflicting deep encoder features (C4/C5) via zero-init bottlenecks.
- SegToDetBridge feeds high-res 80x80 seg features + explicit 5-class coarse seg probabilities into
  all detection levels (P2..P5) using combined Max+Avg pooling so small-vehicle peaks never wash out.
- DetToSegBridge feeds multi-scale detection semantic features + class/centerness probs from P2..P4
  directly into the 80x80 segmentation decoder via zero-initialized residual gating.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fpn import _gn


class TaskResidualAdapter(nn.Module):
    """Lightweight zero-initialized low-rank residual adapter for decoupling encoder stages (C3/C4/C5).

    Supports both pure 1x1 bottleneck mode (legacy) and MTLoRA/MLoRE-aligned Spatial-Channel mode
    (1x1 down -> depthwise 3x3 spatial filter + SE channel gate -> zero-init 1x1 up).
    """

    def __init__(self, channels: int, reduction: int = 4, use_spatial_channel: bool = False) -> None:
        super().__init__()
        self.use_spatial_channel = bool(use_spatial_channel)
        mid = max(channels // reduction, 32)
        self.down = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            _gn(mid, max_groups=8),
            nn.ReLU(inplace=True),
        )
        if self.use_spatial_channel:
            self.spatial = nn.Sequential(
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
                _gn(mid, max_groups=8),
                nn.ReLU(inplace=True),
            )
            se_hidden = max(mid // 4, 8)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(mid, se_hidden, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(se_hidden, mid, kernel_size=1),
                nn.Sigmoid(),
            )
        else:
            self.spatial = None
            self.se = None
        self.up = nn.Conv2d(mid, channels, kernel_size=1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x)
        if self.spatial is not None and self.se is not None:
            h = self.spatial(h)
            h = h * self.se(h)
        return x + self.up(h)


class SegToDetBridge(nn.Module):
    """Feeds 80x80 segmentation features + explicit 5-class probs into Det pyramid (P2..P5)."""

    def __init__(
        self,
        channels: int = 128,
        num_seg_classes: int = 5,
        bridge_channels: int = 32,
        num_levels: int = 4,
    ) -> None:
        super().__init__()
        in_ch = channels + num_seg_classes
        self.compress = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, bridge_channels, kernel_size=1, bias=False),
            _gn(bridge_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        self.gates = nn.ModuleList([nn.Conv2d(bridge_channels, channels, kernel_size=1) for _ in range(num_levels)])
        self.residuals = nn.ModuleList([nn.Conv2d(bridge_channels, channels, kernel_size=1) for _ in range(num_levels)])
        self._zero_init()

    def _zero_init(self) -> None:
        for conv in (*self.gates, *self.residuals):
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(
        self,
        seg_feat: torch.Tensor,
        seg_aux_probs: torch.Tensor,
        det_pyramid: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        # Detach peer task outputs so det loss trains the bridge adapter without distorting seg decoder
        bridge_in = torch.cat([seg_feat.detach(), seg_aux_probs.detach()], dim=1)
        bridge_hi = self.compress(bridge_in)
        enhanced: list[torch.Tensor] = []
        for feat, gate_conv, res_conv in zip(det_pyramid, self.gates, self.residuals):
            out_sz = feat.shape[-2:]
            if out_sz == bridge_hi.shape[-2:]:
                b_lvl = bridge_hi
            else:
                # MaxPool + AvgPool preserves tiny distant-car probability peaks during downsampling
                b_lvl = 0.5 * F.adaptive_avg_pool2d(bridge_hi, output_size=out_sz) + 0.5 * F.adaptive_max_pool2d(
                    bridge_hi, output_size=out_sz
                )
            gate = torch.tanh(gate_conv(b_lvl))
            res = res_conv(b_lvl)
            enhanced.append(feat * (1.0 + gate) + res)
        return enhanced


class DetToSegBridge(nn.Module):
    """Feeds multi-scale detection semantic features + class/centerness probs into Seg 80x80."""

    def __init__(
        self,
        channels: int = 128,
        num_det_classes: int = 4,
        bridge_channels: int = 32,
        num_source_levels: int = 3,
    ) -> None:
        super().__init__()
        self.num_source_levels = num_source_levels
        in_ch = channels + num_det_classes + 1  # cls_feat + cls_probs + ctr_prob
        self.compress_levels = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, bridge_channels, kernel_size=1, bias=False),
                    _gn(bridge_channels, max_groups=8),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_source_levels)
            ]
        )
        self.refine = nn.Sequential(
            nn.Conv2d(bridge_channels, bridge_channels, kernel_size=3, padding=1, groups=bridge_channels, bias=False),
            nn.Conv2d(bridge_channels, bridge_channels, kernel_size=1, bias=False),
            _gn(bridge_channels, max_groups=8),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Conv2d(bridge_channels, channels, kernel_size=1)
        self.residual = nn.Conv2d(bridge_channels, channels, kernel_size=1)
        self._zero_init()

    def _zero_init(self) -> None:
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(
        self,
        seg_feat: torch.Tensor,
        det_outputs: dict[str, list[torch.Tensor]],
    ) -> torch.Tensor:
        target_size = seg_feat.shape[-2:]
        fused = None
        n_use = min(self.num_source_levels, len(det_outputs["cls_feats"]))
        for idx in range(n_use):
            lvl_in = torch.cat(
                [
                    det_outputs["cls_feats"][idx].detach(),
                    det_outputs["cls_logits"][idx].detach().sigmoid(),
                    det_outputs["ctr_logits"][idx].detach().sigmoid(),
                ],
                dim=1,
            )
            b_i = self.compress_levels[idx](lvl_in)
            if b_i.shape[-2:] != target_size:
                b_i = F.interpolate(b_i, size=target_size, mode="bilinear", align_corners=False)
            fused = b_i if fused is None else (fused + b_i)

        assert fused is not None
        bridge = self.refine(fused)
        gate = torch.tanh(self.gate(bridge))
        res = self.residual(bridge)
        return seg_feat * (1.0 + gate) + res
