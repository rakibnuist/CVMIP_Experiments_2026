"""Shared ResNet-18 / ResNet-34 multi-scale encoder returning stages C1..C5."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    resnet18,
    resnet34,
)


class ResNetBackbone(nn.Module):
    """Pretrained ResNet-18/34 shared encoder outputting {c1, c2, c3, c4, c5}.

    For a 320x320 input:
        - c1: [B,  64, 160, 160] (stride 2, pre-maxpool stem for fine boundary details)
        - c2: [B,  64,  80,  80] (stride 4)
        - c3: [B, 128,  40,  40] (stride 8)
        - c4: [B, 256,  20,  20] (stride 16)
        - c5: [B, 512,  10,  10] (stride 32)
    """

    OUT_CHANNELS: dict[str, tuple[int, int, int, int]] = {
        "resnet18": (64, 128, 256, 512),
        "resnet34": (64, 128, 256, 512),
    }

    def __init__(self, arch: str = "resnet34", pretrained: bool = True) -> None:
        super().__init__()
        if arch == "resnet34":
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            net = resnet34(weights=weights)
        elif arch == "resnet18":
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = resnet18(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone '{arch}'. Expected 'resnet18' or 'resnet34'.")

        self.arch = arch
        self.out_channels = self.OUT_CHANNELS[arch]
        self.c1_channels = 64

        self.stem_conv = nn.Sequential(net.conv1, net.bn1, net.relu)  # C1 (stride 2)
        self.stem_pool = net.maxpool
        self.layer1 = net.layer1  # C2 (stride 4)
        self.layer2 = net.layer2  # C3 (stride 8)
        self.layer3 = net.layer3  # C4 (stride 16)
        self.layer4 = net.layer4  # C5 (stride 32)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.stem_conv(x)
        c2 = self.layer1(self.stem_pool(c1))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5}

    def stage_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return trainable parameters grouped by encoder stage for gradient conflict diagnostics."""
        return {
            "C2": [p for p in self.layer1.parameters() if p.requires_grad],
            "C3": [p for p in self.layer2.parameters() if p.requires_grad],
            "C4": [p for p in self.layer3.parameters() if p.requires_grad],
            "C5": [p for p in self.layer4.parameters() if p.requires_grad],
        }
