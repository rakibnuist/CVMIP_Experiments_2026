"""Feature Pyramid Networks (3-level and 4-level FPNs with GroupNorm)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(channels: int, max_groups: int = 16) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvGNReLU(nn.Module):
    """Standard Conv + GroupNorm + ReLU block."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            _gn(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DetFPN345(nn.Module):
    """3-level Feature Pyramid Network over (C3, C4, C5) -> (P3, P4, P5)."""

    def __init__(self, in_channels: tuple[int, int, int] = (128, 256, 512), out_channels: int = 128) -> None:
        super().__init__()
        c3_ch, c4_ch, c5_ch = in_channels
        self.lat3 = nn.Conv2d(c3_ch, out_channels, kernel_size=1)
        self.lat4 = nn.Conv2d(c4_ch, out_channels, kernel_size=1)
        self.lat5 = nn.Conv2d(c5_ch, out_channels, kernel_size=1)

        self.smooth3 = ConvGNReLU(out_channels, out_channels)
        self.smooth4 = ConvGNReLU(out_channels, out_channels)
        self.smooth5 = ConvGNReLU(out_channels, out_channels)

    def forward(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        p5 = self.lat5(feats["c5"])
        p4 = self.lat4(feats["c4"]) + F.interpolate(p5, size=feats["c4"].shape[-2:], mode="nearest")
        p3 = self.lat3(feats["c3"]) + F.interpolate(p4, size=feats["c3"].shape[-2:], mode="nearest")
        return {
            "p3": self.smooth3(p3),
            "p4": self.smooth4(p4),
            "p5": self.smooth5(p5),
        }


class DetFPN2345(nn.Module):
    """4-level Feature Pyramid Network over (C2, C3, C4, C5) -> (P2, P3, P4, P5).

    Includes P2 (stride 4, 80x80) to recover small distant vehicle instances (<32x32 px)
    and align 1-to-1 spatially with the 80x80 segmentation decoder.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int, int] = (64, 128, 256, 512),
        out_channels: int = 128,
    ) -> None:
        super().__init__()
        c2_ch, c3_ch, c4_ch, c5_ch = in_channels
        self.lat2 = nn.Conv2d(c2_ch, out_channels, kernel_size=1)
        self.lat3 = nn.Conv2d(c3_ch, out_channels, kernel_size=1)
        self.lat4 = nn.Conv2d(c4_ch, out_channels, kernel_size=1)
        self.lat5 = nn.Conv2d(c5_ch, out_channels, kernel_size=1)

        self.smooth2 = ConvGNReLU(out_channels, out_channels)
        self.smooth3 = ConvGNReLU(out_channels, out_channels)
        self.smooth4 = ConvGNReLU(out_channels, out_channels)
        self.smooth5 = ConvGNReLU(out_channels, out_channels)

    def forward(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        p5 = self.lat5(feats["c5"])
        p4 = self.lat4(feats["c4"]) + F.interpolate(p5, size=feats["c4"].shape[-2:], mode="nearest")
        p3 = self.lat3(feats["c3"]) + F.interpolate(p4, size=feats["c3"].shape[-2:], mode="nearest")
        p2 = self.lat2(feats["c2"]) + F.interpolate(p3, size=feats["c2"].shape[-2:], mode="nearest")
        return {
            "p2": self.smooth2(p2),
            "p3": self.smooth3(p3),
            "p4": self.smooth4(p4),
            "p5": self.smooth5(p5),
        }


class SharedFPN2345(DetFPN2345):
    """Alias for unified 4-level shared FPN."""
