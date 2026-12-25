"""Multi-scale semantic segmentation decoders with PPM global context and C1 boundary refinement."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fpn import ConvGNReLU, _gn


class PyramidPoolingModule(nn.Module):
    """Lightweight Pyramid Pooling Module (PPM) on C5 (10x10) for global/regional vehicle context."""

    def __init__(self, in_ch: int = 512, out_ch: int = 128, bins: tuple[int, ...] = (1, 2, 5)) -> None:
        super().__init__()
        mid_ch = max(out_ch // len(bins), 32)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(output_size=b),
                    nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                    _gn(mid_ch, max_groups=8),
                    nn.ReLU(inplace=True),
                )
                for b in bins
            ]
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_ch + mid_ch * len(bins), out_ch, kernel_size=3, padding=1, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pyramids = [x] + [
            F.interpolate(stage(x), size=(h, w), mode="bilinear", align_corners=False)
            for stage in self.stages
        ]
        return self.bottleneck(torch.cat(pyramids, dim=1))


class IndependentSegDecoder(nn.Module):
    """PPM-UNet multi-scale semantic decoder branching from ResNet (C2..C5) -> 80x80 features."""

    def __init__(
        self,
        in_channels: tuple[int, int, int, int] = (64, 128, 256, 512),
        decoder_channels: int = 128,
        use_ppm: bool = True,
    ) -> None:
        super().__init__()
        c2_ch, c3_ch, c4_ch, c5_ch = in_channels
        self.use_ppm = bool(use_ppm)
        if self.use_ppm:
            self.c5_proj: nn.Module = PyramidPoolingModule(c5_ch, decoder_channels, bins=(1, 2, 5))
        else:
            self.c5_proj = nn.Conv2d(c5_ch, decoder_channels, kernel_size=1)

        self.lat4 = nn.Conv2d(c4_ch, decoder_channels, kernel_size=1)
        self.lat3 = nn.Conv2d(c3_ch, decoder_channels, kernel_size=1)
        self.lat2 = nn.Conv2d(c2_ch, decoder_channels, kernel_size=1)

        self.up4 = ConvGNReLU(decoder_channels, decoder_channels)
        self.up3 = ConvGNReLU(decoder_channels, decoder_channels)
        self.up2 = ConvGNReLU(decoder_channels, decoder_channels)
        self.refine = ConvGNReLU(decoder_channels, decoder_channels)

    def forward(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        x5 = self.c5_proj(feats["c5"])
        x4 = self.up4(self.lat4(feats["c4"]) + F.interpolate(x5, size=feats["c4"].shape[-2:], mode="bilinear", align_corners=False))
        x3 = self.up3(self.lat3(feats["c3"]) + F.interpolate(x4, size=feats["c3"].shape[-2:], mode="bilinear", align_corners=False))
        x2 = self.up2(self.lat2(feats["c2"]) + F.interpolate(x3, size=feats["c2"].shape[-2:], mode="bilinear", align_corners=False))
        return self.refine(x2)  # [B, 128, 80, 80]


class SharedFPNSegDecoder(nn.Module):
    """Panoptic-FPN-style multi-scale segmentation decoder operating on shared (P2..P5)."""

    def __init__(self, fpn_channels: int = 128) -> None:
        super().__init__()
        self.p5_head = ConvGNReLU(fpn_channels, fpn_channels)
        self.p4_head = ConvGNReLU(fpn_channels, fpn_channels)
        self.p3_head = ConvGNReLU(fpn_channels, fpn_channels)
        self.p2_head = ConvGNReLU(fpn_channels, fpn_channels)
        self.fuse = ConvGNReLU(fpn_channels, fpn_channels)

    def forward(self, p_feats: dict[str, torch.Tensor]) -> torch.Tensor:
        target_size = p_feats["p2"].shape[-2:]
        f2 = self.p2_head(p_feats["p2"])
        f3 = F.interpolate(self.p3_head(p_feats["p3"]), size=target_size, mode="bilinear", align_corners=False)
        f4 = F.interpolate(self.p4_head(p_feats["p4"]), size=target_size, mode="bilinear", align_corners=False)
        f5 = F.interpolate(self.p5_head(p_feats["p5"]), size=target_size, mode="bilinear", align_corners=False)
        return self.fuse(f2 + f3 + f4 + f5)  # [B, 128, 80, 80]


class SegmentationHead(nn.Module):
    """Final semantic segmentation head with optional C1 (160x160) high-res boundary skip."""

    def __init__(
        self,
        in_channels: int = 128,
        num_classes: int = 5,
        dropout: float = 0.1,
        use_c1_skip: bool = True,
        c1_channels: int = 64,
    ) -> None:
        super().__init__()
        self.use_c1_skip = bool(use_c1_skip)
        self.refine80 = ConvGNReLU(in_channels, in_channels)
        if self.use_c1_skip:
            self.c1_proj = nn.Sequential(
                nn.Conv2d(c1_channels, 32, kernel_size=1, bias=False),
                _gn(32, max_groups=8),
                nn.ReLU(inplace=True),
            )
            self.refine160 = ConvGNReLU(in_channels + 32, 64)
            cls_in = 64
        else:
            self.c1_proj = None
            self.refine160 = None
            cls_in = in_channels

        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Conv2d(cls_in, num_classes, kernel_size=1)

    def forward(
        self,
        seg_feat: torch.Tensor,
        output_size: tuple[int, int],
        c1_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.refine80(seg_feat)
        if self.use_c1_skip and c1_feat is not None:
            assert self.c1_proj is not None and self.refine160 is not None
            x_up = F.interpolate(x, size=c1_feat.shape[-2:], mode="bilinear", align_corners=False)
            x = self.refine160(torch.cat([x_up, self.c1_proj(c1_feat)], dim=1))
        x = self.dropout(x)
        logits_hi = self.classifier(x)
        return F.interpolate(logits_hi, size=output_size, mode="bilinear", align_corners=False)
