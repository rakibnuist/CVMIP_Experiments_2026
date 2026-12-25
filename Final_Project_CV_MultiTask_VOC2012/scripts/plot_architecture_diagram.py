"""Generate a publication-grade vector architecture diagram comparing v3 Joint Baseline vs. Joint Improved."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#1D3557",
    textcolor: str = "#111111",
    fontsize: float = 7.9,
    bold: bool = False,
    linestyle: str = "-",
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
        linestyle=linestyle,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
        linespacing=1.22,
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#333333",
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "->,head_width=0.22,head_length=0.28",
            "color": color,
            "lw": 1.6,
            "linestyle": ls,
            "connectionstyle": f"arc3,rad={rad}",
        },
    )


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(14.0, 8.4), dpi=220)
    for ax in (ax_top, ax_bot):
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.axis("off")

    # ================= PANEL A: JOINT BASELINE =================
    ax_top.text(
        0.0,
        0.95,
        "(a) Joint Baseline — Hard Encoder Sharing Only (24.29M Params, Static Loss: L_det + L_seg)",
        fontsize=10.8,
        fontweight="bold",
        color="#1D3557",
    )

    _draw_box(ax_top, 0.00, 0.35, 0.105, 0.28, "Input RGB\n3 × 320 × 320\n(VOC 2012)", "#F1FAEE", "#457B9D", bold=True)
    _draw_box(
        ax_top,
        0.14,
        0.19,
        0.19,
        0.60,
        "Shared ResNet-34\nEncoder (21.28M)\n\nC1: 64×160×160 (s2)\nC2: 64×80×80 (s4)\nC3: 128×40×40 (s8)\nC4: 256×20×20 (s16)\nC5: 512×10×10 (s32)",
        "#DCEEFB",
        "#1D3557",
        bold=True,
        fontsize=7.6,
    )

    # Top Det branch
    _draw_box(ax_top, 0.40, 0.59, 0.165, 0.24, "DetFPN2345\n(C2–C5 → P2–P5)\n128 ch (stride 4–32)", "#FDE2E4", "#E63946", fontsize=7.6)
    _draw_box(ax_top, 0.615, 0.59, 0.165, 0.24, "FCOS-QFL Head\n2-Conv Cls + Reg\nIoU-Aware VFL + GIoU", "#FAD2E1", "#E63946", bold=True, fontsize=7.6)
    _draw_box(ax_top, 0.83, 0.59, 0.16, 0.24, "Det Boxes\n4 Vehicle Classes\nmAP@0.5: 77.88%", "#FFF1F2", "#E63946", fontsize=7.6)

    # Bottom Seg branch
    _draw_box(ax_top, 0.40, 0.15, 0.165, 0.24, "PPM-UNet Decoder\nC5 PPM(1,2,5) → C2\n128 ch @ 80×80", "#E0F2FE", "#1D9BF0", fontsize=7.6)
    _draw_box(ax_top, 0.615, 0.15, 0.165, 0.24, "Seg Head + C1 Skip\n160×160 Boundary\nCE + Soft Dice", "#BAE6FD", "#1D9BF0", bold=True, fontsize=7.6)
    _draw_box(ax_top, 0.83, 0.15, 0.16, 0.24, "Seg Map\n5 Classes (+void)\nmIoU4: 83.23%", "#F0F9FF", "#1D9BF0", fontsize=7.6)

    _arrow(ax_top, 0.113, 0.49, 0.132, 0.49)
    _arrow(ax_top, 0.34, 0.65, 0.392, 0.71)
    _arrow(ax_top, 0.34, 0.33, 0.392, 0.27)
    _arrow(ax_top, 0.573, 0.71, 0.607, 0.71)
    _arrow(ax_top, 0.788, 0.71, 0.822, 0.71)
    _arrow(ax_top, 0.573, 0.27, 0.607, 0.27)
    _arrow(ax_top, 0.788, 0.27, 0.822, 0.27)
    ax_top.text(
        0.69,
        0.48,
        "No Inter-Task Exchange (Static 1:1 Loss → Up to 10× Late-Epoch Detection Gradient Dominance)",
        ha="center",
        va="center",
        fontsize=8.1,
        style="italic",
        color="#9B2226",
    )

    # ================= PANEL B: DUALBRIDGE-MTL (OURS — CANONICAL) =================
    ax_bot.text(
        0.0,
        0.95,
        "(b) DualBridge-MTL (Ours — Canonical): MTLoRA C3–C5 Adapters + Bi-CTFF + Dual-Proj Refiners + Stage-Wise Aligned-DB-MTL (24.76M)",
        fontsize=9.2,
        fontweight="bold",
        color="#1D3557",
    )

    _draw_box(ax_bot, 0.00, 0.36, 0.085, 0.28, "Input RGB\n3×320×320", "#F1FAEE", "#457B9D", bold=True, fontsize=7.5)
    _draw_box(
        ax_bot,
        0.115,
        0.21,
        0.15,
        0.58,
        "Shared ResNet-34\nEncoder (21.28M)\n\nC1, C2 (Shared)\nC3, C4, C5 (Shared)\n\nStage-Wise\nAligned-DB-MTL\n(CVPR23 + NN25)",
        "#DCEEFB",
        "#1D3557",
        bold=True,
        fontsize=7.3,
    )

    # Task adapters on C3/C4/C5
    _draw_box(ax_bot, 0.30, 0.65, 0.11, 0.21, "Det MTLoRA\nC3–C5 (0-init)\n1×1 Low-Rank", "#FEF3C7", "#D97706", bold=True, fontsize=7.2)
    _draw_box(ax_bot, 0.30, 0.14, 0.11, 0.21, "Seg MTLoRA\nC3–C5 (0-init)\n1×1 Low-Rank", "#FEF3C7", "#D97706", bold=True, fontsize=7.2)

    # Dedicated Necks
    _draw_box(ax_bot, 0.44, 0.65, 0.115, 0.21, "DetFPN2345\n(P2–P5, 128ch)", "#FDE2E4", "#E63946", fontsize=7.4)
    _draw_box(ax_bot, 0.44, 0.14, 0.115, 0.21, "PPM-UNet Dec\n(80×80 + Aux5c)", "#E0F2FE", "#1D9BF0", fontsize=7.4)

    # Prob-Enhanced Bi-CTFF Bridge centered cleanly
    _draw_box(
        ax_bot,
        0.515,
        0.43,
        0.225,
        0.14,
        "Prob-Enhanced Bi-CTFF (63K)\n32ch Zero-Init Gated Bridges\n(Max+AvgPool Seg5c ↔ P2–P4 Det)",
        "#D8F3DC",
        "#2D6A4F",
        bold=True,
        fontsize=7.1,
        linestyle="--",
    )

    # Heads & Dual-Symmetric Cross-Task Refiners
    _draw_box(ax_bot, 0.645, 0.65, 0.14, 0.21, "FCOS-QFL Head\n(Stage-1 Boxes)\n→ Cls Feats/Probs", "#FAD2E1", "#E63946", bold=True, fontsize=7.3)
    _draw_box(ax_bot, 0.645, 0.14, 0.14, 0.21, "DetBoxSegRefiner\nDilated(1,3,6)+C1\nLovász+BoxProj", "#BAE6FD", "#1D9BF0", bold=True, fontsize=7.2)

    _draw_box(ax_bot, 0.825, 0.65, 0.165, 0.21, "MaskProjBoxRefiner\n4.4K 1D Mask-Proj\nAP50:79.4 | AP75:58.3", "#FFF1F2", "#E63946", bold=True, fontsize=7.1)
    _draw_box(ax_bot, 0.825, 0.14, 0.165, 0.21, "Box-Modulated Seg\n5 Classes (+void)\nmIoU4: 84.16 (5c: 86.4)", "#F0F9FF", "#1D9BF0", bold=True, fontsize=7.1)

    # Main forward flow arrows
    _arrow(ax_bot, 0.093, 0.50, 0.107, 0.50)
    _arrow(ax_bot, 0.273, 0.65, 0.292, 0.74)
    _arrow(ax_bot, 0.273, 0.35, 0.292, 0.25)
    _arrow(ax_bot, 0.418, 0.755, 0.432, 0.755)
    _arrow(ax_bot, 0.418, 0.245, 0.432, 0.245)
    _arrow(ax_bot, 0.563, 0.755, 0.637, 0.755)
    _arrow(ax_bot, 0.563, 0.245, 0.637, 0.245)
    _arrow(ax_bot, 0.793, 0.755, 0.817, 0.755)
    _arrow(ax_bot, 0.793, 0.245, 0.817, 0.245)

    # Bidirectional cross-task arrows through Bi-CTFF
    _arrow(ax_bot, 0.51, 0.36, 0.565, 0.422, color="#2D6A4F", ls="--")
    _arrow(ax_bot, 0.585, 0.578, 0.61, 0.745, color="#2D6A4F", ls="--")
    ax_bot.text(0.455, 0.50, "Seg→Det\n(Feat+5c Prob)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#2D6A4F")

    _arrow(ax_bot, 0.71, 0.642, 0.68, 0.578, color="#2D6A4F", ls="--")
    _arrow(ax_bot, 0.65, 0.422, 0.625, 0.255, color="#2D6A4F", ls="--")
    ax_bot.text(0.805, 0.50, "DetBox→Seg\n(Box Attn)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#2D6A4F")

    # Stage-2 Seg Mask -> MaskGuidedRoIRefiner arrow on far right
    _arrow(ax_bot, 0.905, 0.36, 0.905, 0.64, color="#7B2CBF", ls=":")
    ax_bot.text(0.955, 0.50, "SegMask\n→ RoI\nCascade", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#7B2CBF")

    ax_bot.text(
        0.50,
        0.03,
        "Strict Pareto Dominance on ALL 4/4 Det & 4/4 Seg Classes: +1.50% mAP@0.5, +7.58% mAP@0.75 & +0.93% mIoU4 vs. Strong JB (+2.01% mAP & +3.80% mIoU4 vs. Regular JB) | -45.7% params vs. separate models.",
        ha="center",
        va="center",
        fontsize=7.4,
        style="italic",
        color="#1D3557",
    )

    plt.tight_layout(h_pad=0.6)
    for ext in ("png", "pdf"):
        plt.savefig(out_dir / f"fig0_architecture_diagram.{ext}", dpi=220)
    plt.close(fig)
    print(f"Saved v3 architecture diagram to {out_dir}/fig0_architecture_diagram.png and .pdf")


if __name__ == "__main__":
    main()
