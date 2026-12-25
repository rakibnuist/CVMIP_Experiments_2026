#!/usr/bin/env python3
"""Build the 12-slide 16:9 widescreen presentation deck for DualBridge-MTL (PASCAL VOC 2012).

Designed to work seamlessly for both the 5-minute core talk (Slides 1-10) and the 15-minute
rubric presentation + Q&A (all 12 slides, with detailed speaker notes on every slide).
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# --- Single source of truth for team metadata ---
RAKIB_ID = "202651200012"
RIAZ_ID = "202651200015"
DIBA_ID = "202651200016"

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PPTX = OUT_DIR / "DualBridge_MTL_Presentation.pptx"

# Crisp academic palette (Navy + Teal + Coral + White Cards)
NAVY = RGBColor(20, 39, 78)
NAVY_DEEP = RGBColor(14, 27, 54)
TEAL = RGBColor(32, 138, 127)
TEAL_LIGHT = RGBColor(232, 246, 244)
CORAL = RGBColor(198, 67, 54)
CORAL_LIGHT = RGBColor(253, 238, 236)
AMBER = RGBColor(196, 118, 16)
AMBER_LIGHT = RGBColor(254, 246, 232)
GREEN = RGBColor(24, 128, 72)
GREEN_LIGHT = RGBColor(232, 248, 238)
SLATE_BG = RGBColor(246, 248, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(214, 222, 235)
TEXT_DARK = RGBColor(24, 34, 52)
TEXT_MUTED = RGBColor(88, 102, 124)
WHITE = RGBColor(255, 255, 255)

FONT = "DejaVu Sans"
TOTAL_SLIDES = 12


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=1.0, rounded=False):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if rounded:
        sh.adjustments[0] = 0.04
    return sh


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text,
    size=12,
    bold=False,
    italic=False,
    color=TEXT_DARK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size=11.0, space_after=4):
    """Add rich bullet list of (bold_prefix, body_text) pairs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "• "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = TEAL
        if head:
            r1 = p.add_run()
            r1.text = head + " "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = TEXT_DARK
    return tb


def add_header_footer(slide, slide_num: int, section_tag: str, title: str, subtitle: str = "") -> None:
    set_bg(slide, SLATE_BG)
    # Top navy bar
    add_rect(slide, 0, 0, 13.333, 0.92, NAVY)
    add_rect(slide, 0, 0.92, 13.333, 0.045, TEAL)
    # Pill badge for section tag
    add_rect(slide, 0.42, 0.14, 2.35, 0.24, TEAL, rounded=True)
    add_text(slide, 0.42, 0.13, 2.35, 0.24, section_tag.upper(), size=8.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 0.42, 0.40, 11.8, 0.44, title, size=19, bold=True, color=WHITE)
    if subtitle:
        add_text(slide, 2.90, 0.14, 9.9, 0.25, subtitle, size=9.5, italic=True, color=RGBColor(200, 218, 240))
    # Clean bottom footer
    add_rect(slide, 0, 7.16, 13.333, 0.34, WHITE, border_color=BORDER, border_pt=0.6)
    add_text(
        slide,
        0.42,
        7.19,
        10.5,
        0.26,
        f"NUIST · Computer Vision & Media Information Processing (2026–2027)  |  DualBridge-MTL (PASCAL VOC 2012)  |  Rakib ({RAKIB_ID}) · Riaz ({RIAZ_ID}) · Kashmeri Diba ({DIBA_ID})",
        size=8.3,
        color=TEXT_MUTED,
    )
    add_text(slide, 11.9, 7.19, 1.0, 0.26, f"{slide_num} / {TOTAL_SLIDES}", size=8.8, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    """Insert an image centered inside (x, y, max_w, max_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    cx = x + 0.5 * (max_w - w)
    cy = y + 0.5 * (max_h - h)
    return slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=9.2, highlight_rows=None):
    highlight_rows = set(highlight_rows or [])
    nrows = len(rows) + 1
    ncols = len(headers)
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths is not None:
        for ci, cw in enumerate(col_widths):
            tbl.columns[ci].width = Inches(cw)

    for ci, hdr in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = hdr
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(rows):
        is_hl = ri in highlight_rows
        bg = TEAL_LIGHT if is_hl else (CARD_BG if ri % 2 == 0 else SLATE_BG)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (ci == 0 and is_hl)
            r.font.color.rgb = NAVY if is_hl else TEXT_DARK
    return shape


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY_DEEP)
    add_rect(s1, 0, 0, 0.24, 7.5, TEAL)
    add_rect(s1, 0.24, 0, 13.093, 0.08, TEAL)

    add_rect(s1, 0.72, 0.68, 5.2, 0.38, TEAL, rounded=True)
    add_text(
        s1, 0.72, 0.68, 5.2, 0.38,
        "NUIST · COMPUTER VISION & MEDIA INFORMATION PROCESSING",
        size=9.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    add_text(
        s1, 0.72, 1.30, 11.9, 1.45,
        "DualBridge-MTL: Joint Object Detection and\nSemantic Segmentation with a Shared Backbone",
        size=32, bold=True, color=WHITE,
    )
    add_text(
        s1, 0.72, 2.86, 11.6, 0.72,
        "Low-Rank Task Adapters, Dual-Symmetric Cross-Task Refinement, and Stage-Wise Aligned-DB-MTL\nEvaluated on the 4-Class Vehicle Subset of PASCAL VOC 2012 (car · bus · motorbike · train)",
        size=14, color=RGBColor(196, 216, 240),
    )

    # 4 Hero KPI Cards
    kpis = [
        ("79.38% / 58.26%", "mAP@0.50 / Strict mAP@0.75", "+1.50% AP50 · +7.58% AP75 vs JB", TEAL),
        ("84.16% (84.29%)", "mIoU 4-fg (Ep-80 Converged)", "+3.80% vs Classic · +1.95% Ep80 vs JB", GREEN),
        ("4 / 4  &  4 / 4", "All-Class Strict Pareto Win", "Beats JB on every Det & Seg class", AMBER),
        ("-45.7% Params", "24.76M vs 45.58M Separate", "59.1 FPS real-time · C5 conflict -4.2%", RGBColor(59, 130, 246)),
    ]
    for i, (big, lbl, sub, col) in enumerate(kpis):
        kx = 0.72 + i * 3.04
        add_rect(s1, kx, 3.92, 2.84, 1.56, RGBColor(26, 46, 86), border_color=col, border_pt=1.8, rounded=True)
        add_rect(s1, kx, 3.92, 2.84, 0.08, col)
        add_text(s1, kx + 0.12, 4.10, 2.60, 0.48, big, size=20, bold=True, color=WHITE)
        add_text(s1, kx + 0.12, 4.62, 2.60, 0.34, lbl, size=10.5, bold=True, color=RGBColor(210, 228, 246))
        add_text(s1, kx + 0.12, 5.02, 2.60, 0.36, sub, size=9.2, color=RGBColor(166, 194, 226))

    # Team strip
    add_rect(s1, 0.72, 5.90, 11.96, 1.05, RGBColor(20, 37, 70), border_color=RGBColor(60, 88, 134), border_pt=1.0, rounded=True)
    add_text(
        s1, 0.94, 6.02, 11.5, 0.36,
        f"Team:  Abdullah Al Rakib (Du Guangzhi, {RAKIB_ID})   ·   Riaz ({RIAZ_ID})   ·   Kashmeri Diba ({DIBA_ID})",
        size=12.5, bold=True, color=WHITE,
    )
    add_text(
        s1, 0.94, 6.44, 11.5, 0.36,
        "School of Computer Science, Nanjing University of Information Science & Technology (NUIST)  |  First Semester, Academic Year 2026–2027",
        size=10.2, color=RGBColor(180, 200, 228),
    )
    set_notes(
        s1,
        "Good morning everyone. Today our team — Rakib, Riaz, and Diba — presents DualBridge-MTL, our shared-backbone multi-task network for simultaneous vehicle detection and semantic segmentation on PASCAL VOC 2012. In 5 to 10 minutes we will show why naive joint training fails, how our 4 literature-aligned upgrades achieve strict Pareto dominance across every single vehicle class, and how a 4.4K-parameter mask-projection refiner jumps strict mAP@0.75 localization by +7.58%."
    )

    # =========================================================================
    # SLIDE 2: TASK DEFINITION & DATASET AUDIT
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, 2, "1. Problem & Data", "Task Definition & PASCAL VOC 2012 Four-Class Subset Audit", "Strict compliance with assignment specifications (320×320, frozen seed=42)")

    # Left card: Task & Data Rules
    add_rect(s2, 0.42, 1.18, 5.55, 5.76, CARD_BG, border_color=BORDER, rounded=True)
    add_text(s2, 0.60, 1.30, 5.20, 0.34, "Problem Formulation & Frozen Dataset Protocol", size=13, bold=True, color=NAVY)
    add_bullets(
        s2, 0.60, 1.68, 5.20, 2.30,
        [
            ("Dual Objective:", "Predict 4-class vehicle bounding boxes (mAP@0.50 & strict mAP@0.75) and 5-class dense pixel masks (mIoU 4-fg & 5-all) from one ResNet-34 encoder."),
            ("Exact VOC 2012 Split:", "Filtered from official Segmentation train/val lists to images containing ≥1 of {car, bus, motorbike, train}: 340 train / 320 val paired images (0 overlap, 0 XML/mask mismatches)."),
            ("Label Hygiene:", "16 non-target VOC classes merged to background (0) in seg & ignored in det; VOC void border (255) ignored; uniform 320×320 synchronized transforms (8/8 unit tests PASS)."),
        ],
        size=10.2, space_after=5,
    )

    # Mini dataset table inside left card
    add_table(
        s2, 0.60, 4.18, 5.18, 1.85,
        ["Class", "Train Imgs", "Train Boxes", "Val Imgs", "Val Boxes", "Val Px %"],
        [
            ["car", "128", "209 (169)", "127", "249 (198)", "6.37%"],
            ["bus", "78", "121 (114)", "74", "116 (106)", "7.66%"],
            ["motorbike", "81", "101 (100)", "76", "103 (101)", "4.59%"],
            ["train", "83", "96 (94)", "84", "93 (89)", "6.95%"],
            ["bg / void", "340", "—", "320", "—", "69.9 / 4.5%"],
        ],
        col_widths=[1.08, 0.80, 0.92, 0.72, 0.90, 0.76],
        font_size=8.6,
        highlight_rows=[0],
    )
    add_rect(s2, 0.60, 6.18, 5.18, 0.62, AMBER_LIGHT, border_color=AMBER, border_pt=1.0, rounded=True)
    add_text(
        s2, 0.72, 6.23, 4.95, 0.52,
        "Data Insight: 'car' has >2× more boxes than bus/train yet fewer pixels → directly motivates adding high-res P2 (stride-4, 80×80) detection!",
        size=9.3, bold=True, color=AMBER,
    )

    # Right card: Sanity GT Visual Grid
    add_rect(s2, 6.18, 1.18, 6.72, 5.76, CARD_BG, border_color=BORDER, rounded=True)
    add_text(s2, 6.36, 1.30, 6.36, 0.34, "Verified Synchronized 320×320 Ground-Truth Alignment (Val Split)", size=12.5, bold=True, color=NAVY)
    add_picture_fit(s2, FIGS / "sanity_val_gt.png", 6.32, 1.70, 6.44, 4.72)
    add_text(
        s2, 6.36, 6.50, 6.36, 0.36,
        "Exact pixel-to-box geometric lock across resize, horizontal flip, and scale-jitter crop/pad (NEAREST mask + BILINEAR RGB).",
        size=9.2, italic=True, color=TEXT_MUTED, align=PP_ALIGN.CENTER,
    )
    set_notes(
        s2,
        "We strictly follow every requirement from the assignment PDF: official PASCAL VOC 2012 filtered to the 4 target vehicle classes, giving 340 training and 320 validation paired images at 320x320 with zero overlap. Auditing the data immediately revealed a key scale asymmetry: cars appear over twice as often as buses or trains yet occupy fewer total pixels, directly motivating high-resolution P2 stride-4 detection."
    )

    # =========================================================================
    # SLIDE 3: DIAGNOSING MULTI-TASK CONFLICT (WHY NAIVE SHARING FAILS)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, 3, "2. Diagnosis", "Why Naive Joint Training Fails: Stage-Wise Conflict Telemetry", "Answering Q1: Hard sharing causes negative transfer in segmentation & strict box localization")

    # Top 3 diagnostic stat cards
    diag_cards = [
        ("Negative Transfer in Seg", "-2.11% Classic  |  -1.01% Ep-80 Strong", "Naive Joint Baseline drops segmentation mIoU vs Seg-Only (82.47→80.36% classic; 83.35→82.34% converged strong).", CORAL, CORAL_LIGHT),
        ("Strict Box Blur (mAP@0.75)", "-0.86% vs Det-Only (51.54 → 50.68%)", "Even when loose AP@0.50 edges up (+0.36%), hard sharing softens tight box edges (train -6.45%, car -2.20%).", AMBER, AMBER_LIGHT),
        ("Deep C5 Bottleneck & 17× Spike", "C5 cos drops >50%  |  27.5% Conflict", "Detection gradients dominate segmentation up to 17× in late epochs as L_seg decays faster than L_det.", NAVY, TEAL_LIGHT),
    ]
    for i, (t, big, desc, col, bg) in enumerate(diag_cards):
        cx = 0.42 + i * 4.24
        add_rect(s3, cx, 1.16, 4.02, 1.62, bg, border_color=col, border_pt=1.3, rounded=True)
        add_text(s3, cx + 0.14, 1.24, 3.74, 0.28, t, size=11, bold=True, color=col)
        add_text(s3, cx + 0.14, 1.54, 3.74, 0.34, big, size=12.5, bold=True, color=TEXT_DARK)
        add_text(s3, cx + 0.14, 1.92, 3.74, 0.78, desc, size=9.4, color=TEXT_DARK)

    # Bottom wide card: Two-column root cause + design principles
    add_rect(s3, 0.42, 2.98, 6.12, 3.96, CARD_BG, border_color=BORDER, rounded=True)
    add_text(s3, 0.60, 3.10, 5.76, 0.34, "Three Root Causes Uncovered by C2–C5 Telemetry", size=13, bold=True, color=NAVY)
    add_bullets(
        s3, 0.60, 3.52, 5.76, 3.30,
        [
            ("1. Representation Entanglement at C4/C5:", "Cosine similarity between Det and Seg gradients drops from +0.074 (C2) to +0.034 (C5), where conflict peaks at 27.5% — low-level edges cooperate, deep semantics diverge."),
            ("2. Severe Gradient-Norm Dominance:", "L_seg drops rapidly (1.68 → 0.06) while L_det stays near 1.0, producing 5.0× mean (7.8× at C5, 17× peak) detection gradient dominance that starves segmentation."),
            ("3. Missed Cross-Task Error Synergy:", "Error audit of Stage-1 models shows 77.2% of segmentation errors occur inside predicted detection boxes, while high-res masks already trace sharper edges than Stage-1 boxes."),
        ],
        size=10.3, space_after=8,
    )

    add_rect(s3, 6.76, 2.98, 6.14, 3.96, CARD_BG, border_color=TEAL, border_pt=1.4, rounded=True)
    add_text(s3, 6.94, 3.10, 5.78, 0.34, "Mapping Root Causes → 2023–2026 Literature Solution", size=13, bold=True, color=TEAL)
    add_bullets(
        s3, 6.94, 3.52, 5.78, 3.30,
        [
            ("Decouple C3–C5 (MTLoRA, CVPR 2024; IEEE TPAMI 2025/26):", "Zero-init pointwise 1×1 low-rank task adapters give Det & Seg separate subspaces without modifying shared ResNet-34."),
            ("Bidirectional Feature Exchange (BridgeNet, TPAMI 2025):", "Detached 32-ch gated Bi-CTFF (63K) passes calibrated 5-class seg probs ↔ multi-scale det towers safely."),
            ("Dual-Symmetric Refinement (ALLNet CVPR 2026; BoxInst):", "DetBoxSegRefiner fixes interior mask errors, while 4.4K MaskProjBoxRefiner snaps boxes onto 160×160 mask edges."),
            ("Stage-Wise Balancing (Aligned-MTL CVPR 2023 + DB-MTL NN 2025):", "Log-loss scaling + closed-form 2×2 Gram alignment per stage equalizes norms & resolves directional conflict."),
        ],
        size=10.1, space_after=7,
    )
    set_notes(
        s3,
        "Before inventing modules blindly, we instrumented ResNet-34 stages C2 through C5 to measure exact task gradient alignment. We found three concrete causes of negative transfer: deep-stage entanglement at C5 where cosine alignment drops by half, late-epoch detection gradient dominance peaking at 17x, and an untapped geometric opportunity where 77.2% of segmentation errors fall inside predicted boxes. Each pillar of DualBridge-MTL maps 1-to-1 to a 2023-2026 top-venue method targeting these exact causes."
    )

    # =========================================================================
    # SLIDE 4: DUALBRIDGE-MTL ARCHITECTURE
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, 4, "3. Architecture", "DualBridge-MTL: Canonical Shared-ResNet-34 Architecture (24.76M)", "Only +0.47M (+1.9%) over Joint Baseline — 45.7% smaller than two independent models")

    add_rect(s4, 0.42, 1.14, 12.48, 4.54, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s4, FIGS / "fig0_architecture_diagram.png", 0.52, 1.20, 12.28, 4.42)

    pillars = [
        ("Pillar 1 · 0.35M", "MTLoRA 1×1 Adapters (C3–C5)", "Zero-init pointwise bottlenecks preserve spatial locality (beats DW-3×3+SE by +3.15% mIoU).", AMBER),
        ("Pillar 2 · 63K", "Prob-Enhanced Bi-CTFF", "Detached 5c seg probs (Max+AvgPool) → P2–P5 & det towers → 80×80 seg.", TEAL),
        ("Pillar 3 · 57K", "Dual-Symmetric Refiners", "DetBoxSegRefiner (52K, dilated 1,3,6) + MaskProjBoxRefiner (4.4K 1D proj).", CORAL),
        ("Pillar 4 · 0 Params", "Stage-Wise Aligned-DB-MTL", "Log-loss smoothing (τ=0.15) + closed-form 2×2 Gram alignment per stage.", NAVY),
    ]
    for i, (tag, head, desc, col) in enumerate(pillars):
        px = 0.42 + i * 3.16
        add_rect(s4, px, 5.80, 3.00, 1.22, CARD_BG, border_color=col, border_pt=1.3, rounded=True)
        add_text(s4, px + 0.10, 5.86, 2.80, 0.22, tag, size=8.5, bold=True, color=col)
        add_text(s4, px + 0.10, 6.08, 2.80, 0.26, head, size=9.8, bold=True, color=TEXT_DARK)
        add_text(s4, px + 0.10, 6.36, 2.80, 0.62, desc, size=8.4, color=TEXT_MUTED)
    set_notes(
        s4,
        "Here is our canonical DualBridge-MTL architecture compared directly against the Joint Baseline. The entire 21.28M ResNet-34 encoder remains 100% shared. We add only 0.47M total parameters across four clean, zero-initialized pillars: pointwise MTLoRA adapters at C3-C5, 63K probability-enhanced Bi-CTFF bridges, 57K dual-symmetric cross-task refiners, and zero-parameter Stage-Wise Aligned-DB-MTL optimization."
    )

    # =========================================================================
    # SLIDE 5: KEY INNOVATIONS — DUAL PROJECTION & STAGE-WISE ALIGNED-DB-MTL
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, 5, "4. Methodology", "Inside the Two Key Innovations: Dual 1D Projection & Aligned-DB-MTL", "Mathematical symmetry & small-data parameter discipline on 340 VOC training images")

    # Left card: Dual-Symmetric Refinement
    add_rect(s5, 0.42, 1.18, 6.14, 5.76, CARD_BG, border_color=TEAL, border_pt=1.3, rounded=True)
    add_text(s5, 0.60, 1.30, 5.78, 0.34, "A. Dual-Symmetric Box ↔ Mask Refinement (57K Total)", size=13, bold=True, color=TEAL)

    add_rect(s5, 0.60, 1.72, 5.78, 1.62, TEAL_LIGHT, border_color=TEAL, border_pt=0.8, rounded=True)
    add_text(s5, 0.74, 1.78, 5.50, 0.26, "Direction 1: DetBox → Seg (DetBoxSegRefiner, 52K + Lovász + BoxProj)", size=10.5, bold=True, color=NAVY)
    add_bullets(
        s5, 0.74, 2.06, 5.50, 1.24,
        [
            ("Box-Region Attention:", "Rasterizes Stage-1 boxes (≥0.15) into 5-ch soft box attention → dilated (d=1,3,6) context + zero-init 320×320 box-prior logit modulator."),
            ("IoU-Direct Loss:", "CE + Soft Dice + 0.5·Lovász-Softmax + 0.2·BoxInst 1D Projection Dice."),
        ],
        size=9.5, space_after=3,
    )

    add_rect(s5, 0.60, 3.48, 5.78, 2.15, CORAL_LIGHT, border_color=CORAL, border_pt=0.8, rounded=True)
    add_text(s5, 0.74, 3.54, 5.50, 0.26, "Direction 2: SegMask → Det (MaskProjBoxRefiner, ONLY 4,381 Params!)", size=10.5, bold=True, color=CORAL)
    add_bullets(
        s5, 0.74, 3.82, 5.50, 1.76,
        [
            ("Exact 10×10 Ring Geometry:", "1.25× expanded RoIAlign on detached 160×160 seg probs → [1:9,1:9] = exact inner box; strips {0,9} = exact 12.5% outer boundary ring."),
            ("52-D Pure Geometric Vector:", "40-D horizontal/vertical max & mean 1D projections (exact dual of BoxInst) + 12 ring/class-purity/box scalars → zero-init MLP (52→48→32→5)."),
            ("Zero Overfitting:", "118× smaller than 518K ConvFC RoI → jumps mAP@0.75 from 50.10% → 58.26% (+8.16%)!"),
        ],
        size=9.4, space_after=3,
    )

    add_rect(s5, 0.60, 5.78, 5.78, 0.98, SLATE_BG, border_color=BORDER, rounded=True)
    add_text(
        s5, 0.74, 5.84, 5.50, 0.86,
        "Why 4.4K beats 518K on 340 images: Heavy visual RoI FC heads memorize training proposals by Epoch 24; pure 1D mask-boundary projections generalize monotonically through Epoch 70–80.",
        size=9.5, bold=True, color=NAVY,
    )

    # Right card: Stage-Wise Aligned-DB-MTL
    add_rect(s5, 6.76, 1.18, 6.14, 5.76, CARD_BG, border_color=NAVY, border_pt=1.3, rounded=True)
    add_text(s5, 6.94, 1.30, 5.78, 0.34, "B. Stage-Wise Aligned-DB-MTL (O(1) Closed-Form)", size=13, bold=True, color=NAVY)
    add_bullets(
        s5, 6.94, 1.72, 5.78, 2.25,
        [
            ("Why Global Balancing Isn't Enough:", "C2 norm ratio is 3.4× while C5 spikes to 8.7–17×. One global scalar under-corrects C5 and over-corrects C2."),
            ("Step 1 — Smoothed DB-MTL (NN 2025):", "Rescale each stage's raw gradients by 1 / (L_t + τ) with τ=0.15 so late-epoch near-zero L_seg (0.05) never explodes."),
            ("Step 2 — Closed-Form Aligned-MTL (CVPR 2023):", "Form each stage's 2×2 Gram matrix G_s = V_s diag(λ1, λ2) V_s^T and compute condition-number-1 weights α_s = √λ2 · V_s diag(λ1^-½, λ2^-½) V_s^T · 1."),
        ],
        size=9.8, space_after=6,
    )

    add_rect(s5, 6.94, 4.10, 5.78, 1.48, RGBColor(235, 241, 250), border_color=NAVY, border_pt=0.9, rounded=True)
    add_text(s5, 7.08, 4.16, 5.50, 0.28, "Verified Numerical Example (Worst-Case C5 Step: 10× Det, cos = -0.40)", size=9.8, bold=True, color=NAVY)
    add_text(
        s5, 7.08, 4.46, 5.50, 1.06,
        "• Static 1:1 sum:   eff_ratio = 10.0×,  cos(u, g_seg) = -0.31  (destroys seg!)\n"
        "• Aligned-DB-MTL:  eff_ratio = 1.25×,  cos(u, g_det) = +0.68,  cos(u, g_seg) = +0.40\n"
        "→ Strictly positive Pareto descent for BOTH tasks at O(1) cost (2-pass zero-sync).",
        size=9.4, color=TEXT_DARK,
    )

    add_rect(s5, 6.94, 5.78, 5.78, 0.98, GREEN_LIGHT, border_color=GREEN, rounded=True)
    add_text(
        s5, 7.08, 5.84, 5.50, 0.86,
        "Proven Consistently in 2×2 Ablations: Stage-Wise Aligned-DB-MTL beats Global DB-MTL both alone (+0.79% AP, +1.02% Ep80 mIoU vs JB) AND inside DualBridge-MTL (+1.20% mIoU4, +3.13% AP75)!",
        size=9.5, bold=True, color=GREEN,
    )
    set_notes(
        s5,
        "Two innovations drive our largest gains. On the left, our MaskProjBoxRefiner uses only 4,381 parameters — 118 times fewer than a standard convolutional FC RoI head. By reading 1D horizontal and vertical mask projections plus the exact outer boundary ring on 160x160 masks, it cannot overfit 340 images and jumps mAP@0.75 by +8.16%. On the right, Stage-Wise Aligned-DB-MTL solves the 2x2 Gram eigendecomposition independently at each ResNet stage so even a 10x conflicting C5 step yields positive descent for both tasks."
    )

    # =========================================================================
    # SLIDE 6: CORE QUANTITATIVE RESULTS (4 MODES + REGULAR REFERENCE)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, 6, "5. Core Results", "Quantitative Comparison: Strict Pareto Dominance Across All 4 Classes", "Frozen PASCAL VOC 2012 val split (320 images, 320×320, seed=42)")

    add_table(
        s6, 0.42, 1.14, 12.48, 2.38,
        ["Setting (seed=42)", "Params", "mAP@0.50 (ΔJB)", "mAP@0.75 (ΔJB)", "mIoU 4-fg (ΔJB)", "Ep-80 mIoU4", "mIoU 5-all", "MTL Avg"],
        [
            ["Classic Regular Joint Baseline (v2 Archive, P3–P5/UNet)", "23.60M", "77.37% (-0.51)", "—", "80.36% (-2.87)", "—", "83.25%", "78.87%"],
            ["1. Detection Only (P2–P5 + QFL + EMA)", "22.60M", "77.52% (-0.36)", "51.54% (+0.86)", "—", "—", "—", "—"],
            ["2. Segmentation Only (PPM-UNet + C1 + EMA)", "22.98M", "—", "—", "83.37% (+0.14)", "83.35%", "85.78%", "—"],
            ["3. Joint Baseline (Hard Sharing, Static 1:1)", "24.29M", "77.88% (ref)", "50.68% (ref)", "83.23% (ref)", "82.34%", "85.60%", "80.56%"],
            ["4. DualBridge-MTL (Ours — Canonical)", "24.76M", "79.38% (+1.50)", "58.26% (+7.58)", "84.16% (+0.93)", "84.29% (+1.95)", "86.40% (+0.80)", "81.77% (+1.21)"],
        ],
        col_widths=[3.68, 0.85, 1.48, 1.48, 1.48, 1.25, 1.16, 1.10],
        font_size=9.1,
        highlight_rows=[4],
    )

    add_rect(s6, 0.42, 3.66, 12.48, 3.36, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s6, FIGS / "fig2_per_class_comparison.png", 0.54, 3.72, 12.24, 3.24)
    set_notes(
        s6,
        "Here are our headline results on the exact same frozen 320-image validation split and seed 42. Compared to the Strong Joint Baseline, DualBridge-MTL improves mAP@0.50 by +1.50%, strict mAP@0.75 by +7.58%, and mIoU 4-fg by +0.93% at peak and +1.95% at converged Epoch 80 — winning all 4 out of 4 detection classes and all 4 out of 4 segmentation classes simultaneously. Compared to the Classic Regular Joint Baseline, the gains are +2.01% mAP@0.50 and +3.80% mIoU 4-fg."
    )

    # =========================================================================
    # SLIDE 7: LEARNING TRAJECTORIES & STRICT LOCALIZATION (mAP@0.75)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, 7, "6. Convergence & Precision", "80-Epoch Trajectories & Strict Localization Breakthrough (mAP@0.75)", "Zero late-epoch segmentation decay + massive tight-box precision across every vehicle class")

    add_rect(s7, 0.42, 1.16, 12.48, 3.36, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s7, FIGS / "fig1_learning_curves.png", 0.56, 1.22, 12.20, 3.24)

    # Bottom left: mAP@0.75 breakdown table
    add_rect(s7, 0.42, 4.66, 7.65, 2.36, CARD_BG, border_color=TEAL, border_pt=1.2, rounded=True)
    add_text(s7, 0.58, 4.74, 7.35, 0.30, "Strict Localization Precision (mAP@0.75 — Box IoU ≥ 75%)", size=11.5, bold=True, color=NAVY)
    add_table(
        s7, 0.58, 5.08, 7.33, 1.82,
        ["Model", "mAP@50", "mAP@75", "car", "bus", "moto", "train"],
        [
            ["Detection Only (P2–P5 + QFL)", "77.52%", "51.54%", "38.04", "61.94", "41.58", "64.59"],
            ["Joint Baseline (Hard Sharing)", "77.88%", "50.68%", "35.84", "64.02", "44.73", "58.14"],
            ["Stage-2 ConvFC RoI (518K)", "80.09%", "50.10%", "35.22", "67.10", "38.87", "59.21"],
            ["DualBridge-MTL + Global DB-MTL", "79.14%", "55.13%", "39.25", "66.53", "50.97", "63.75"],
            ["DualBridge-MTL (Ours — Canonical)", "79.38%", "58.26%", "40.65", "69.89", "51.45", "71.05"],
        ],
        col_widths=[2.53, 0.80, 0.88, 0.78, 0.78, 0.78, 0.78],
        font_size=8.6,
        highlight_rows=[4],
    )

    # Bottom right: Key Takeaways
    add_rect(s7, 8.26, 4.66, 4.64, 2.36, TEAL_LIGHT, border_color=TEAL, border_pt=1.2, rounded=True)
    add_text(s7, 8.42, 4.76, 4.32, 0.30, "Why This Matters Scientifically", size=11.5, bold=True, color=NAVY)
    add_bullets(
        s7, 8.42, 5.10, 4.32, 1.84,
        [
            ("No Late-Epoch Collapse:", "DualBridge-MTL climbs cleanly to 84.34% peak / 84.29% @ Ep 80 while JB decays to 82.34%."),
            ("Massive Rigid-Body Tightening:", "train AP@75 jumps +12.91% (58.1→71.1%) and bus +5.87% (64.0→69.9%) from 160×160 mask profiles."),
            ("Articulated Gain:", "motorbike jumps +6.72% AP@75 & +3.09% IoU vs single-task."),
        ],
        size=9.3, space_after=4,
    )
    set_notes(
        s7,
        "The top learning curves prove our gains are stable across training, not early-stopping luck: DualBridge-MTL stays cleanly above Joint Baseline on both tasks and climbs to 84.29% mIoU at Epoch 80. Below, the strict mAP@0.75 table shows the real power of our 4.4K MaskProjBoxRefiner: while the 518K ConvFC head overfits down to 50.10%, our lightweight geometric refiner leaps to 58.26%, gaining nearly +13% on train and +6.7% on motorbike."
    )

    # =========================================================================
    # SLIDE 8: STAGE-WISE GRADIENT CONFLICT ANALYSIS (+10% BONUS)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, 8, "7. Conflict Analysis (+Bonus)", "Stage-Wise ResNet-34 (C2–C5) Gradient Conflict Telemetry", "Quantifying representation entanglement, conflict reduction, and gradient-norm balance")

    add_rect(s8, 0.42, 1.16, 12.48, 3.86, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s8, FIGS / "fig3_gradient_conflict_analysis.png", 0.54, 1.24, 12.24, 3.70)

    c_notes = [
        ("Panel (a): Deep Entanglement", "Cosine similarity drops >50% from C2 (+0.074) to C5 (+0.034), confirming low-level edges cooperate while deep semantics compete.", NAVY),
        ("Panel (b): Adapters + Aligned-DB", "Optimizer alone (+Aligned-DB) helps C3/C4 (18.3%/19.6%) but leaves C5 at 29.2%. Adding MTLoRA adapters cuts C5 to 23.3% (-4.2%) and overall to 18.8% (-4.2%).", TEAL),
        ("Panel (c): Eliminating 17× Dominance", "Raw Det/Seg gradient norm ratio spikes to 17× late in training. Stage-Wise Aligned-DB-MTL holds effective balance tightly near 1.0–3.0×.", GREEN),
    ]
    for i, (h, body, col) in enumerate(c_notes):
        cx = 0.42 + i * 4.24
        add_rect(s8, cx, 5.18, 4.02, 1.84, CARD_BG, border_color=col, border_pt=1.3, rounded=True)
        add_rect(s8, cx, 5.18, 4.02, 0.08, col)
        add_text(s8, cx + 0.14, 5.32, 3.74, 0.30, h, size=11, bold=True, color=col)
        add_text(s8, cx + 0.14, 5.66, 3.74, 1.26, body, size=9.6, color=TEXT_DARK)
    set_notes(
        s8,
        "This figure directly addresses the bonus rubric on multi-task conflict analysis. Panel A confirms cosine similarity halves by stage C5. Panel B reveals a crucial causal interaction: gradient balancing alone cannot fix C5 conflict without architectural decoupling, whereas combining MTLoRA adapters with Stage-Wise Aligned-DB-MTL reduces conflicts at every single ResNet stage. Panel C shows our balancer holding effective task gradient ratios tightly near 1.0 even when raw detection gradients spike to 17x."
    )

    # =========================================================================
    # SLIDE 9: VISUAL COMPARISONS (SIDE-BY-SIDE VALIDATION GALLERY)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, 9, "8. Visual Proof", "Side-by-Side Qualitative Validation Comparisons", "GT Boxes & Mask vs. Joint Baseline vs. DualBridge-MTL on identical 320×320 images")

    add_rect(s9, 0.42, 1.14, 9.20, 5.88, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s9, FIGS / "fig4_visual_comparisons.png", 0.50, 1.20, 9.04, 5.76)

    add_rect(s9, 9.80, 1.14, 3.10, 5.88, CARD_BG, border_color=TEAL, border_pt=1.3, rounded=True)
    add_text(s9, 9.94, 1.26, 2.82, 0.34, "Four Dramatic Fixes", size=12.5, bold=True, color=NAVY)
    cases = [
        ("Row 1 · Car (2009_002618)", "Eliminates motorbike bleed on car hood: 44.6% → 99.3% fg IoU (+54.7%).", GREEN),
        ("Row 2 · Bus (2007_005978)", "Fixes car→bus box error & train/bus split mask: 20.2% → 97.2% fg IoU (+77.0%).", TEAL),
        ("Row 3 · Moto (2010_004697)", "Recovers completely missed motorbike box (0.69) & boosts IoU 57.0% → 75.2%.", AMBER),
        ("Row 4 · Train (2008_002900)", "Recovers missed grayscale train (0.69) & fills freight-car mask 42.9% → 59.6%.", NAVY),
    ]
    for i, (t, desc, col) in enumerate(cases):
        cy = 1.72 + i * 1.28
        add_rect(s9, 9.94, cy, 2.82, 1.14, SLATE_BG, border_color=col, border_pt=1.0, rounded=True)
        add_text(s9, 10.04, cy + 0.06, 2.62, 0.28, t, size=9.4, bold=True, color=col)
        add_text(s9, 10.04, cy + 0.36, 2.62, 0.72, desc, size=8.8, color=TEXT_DARK)
    set_notes(
        s9,
        "Visually, the improvement is unmistakable. On the close-up car in Row 1, Joint Baseline leaks motorbike pixels onto the hood while DualBridge-MTL hits 99.3% IoU. In Row 2, Joint Baseline mislabels a bus as a car and splits its mask across bus and train at 20.2% IoU, whereas DualBridge-MTL detects bus 0.94 and reaches 97.2% IoU. Rows 3 and 4 show completely missed motorbike and train detections recovered with sharper masks."
    )

    # =========================================================================
    # SLIDE 10: FAILURE CASE AUDIT & LIMITATIONS
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, 10, "9. Error Analysis", "Categorized Failure Case Audit & Honest Limitations", "All four required failure archetypes systematically identified & analyzed")

    add_rect(s10, 0.42, 1.14, 7.92, 5.88, CARD_BG, border_color=BORDER, rounded=True)
    add_picture_fit(s10, FIGS / "fig5_failure_cases.png", 0.50, 1.20, 7.76, 5.76)

    add_rect(s10, 8.52, 1.14, 4.38, 5.88, CARD_BG, border_color=CORAL, border_pt=1.2, rounded=True)
    add_text(s10, 8.68, 1.26, 4.06, 0.34, "Root Causes & Future Mitigations", size=12.5, bold=True, color=CORAL)
    fails = [
        ("1. Missed Small Objects (2008_007804)", "Tiny highway cars occupy 0.10% of 320×320 (~10×10 px; Recall 40%). Fix: multi-scale inference or higher-res tiling."),
        ("2. Seg Boundary Overflow (2011_001669)", "Shot from inside a train window (only tiny car labeled); PPM context hallucinates train on dark window frame."),
        ("3. Det–Seg Class Mismatch (2010_006070)", "Truncated blue car beside a bicycle (non-target bg class) yields car 0.83 box + motorbike mask bleed on wheel."),
        ("4. Mutual Task Interference (2008_005676)", "Classic Joint Baseline negative transfer: pole-occluded yellow bus detected as bus 0.36 yet painted as motorbike (95% → 3% IoU)."),
    ]
    for i, (t, desc) in enumerate(fails):
        fy = 1.72 + i * 1.28
        add_rect(s10, 8.68, fy, 4.06, 1.16, CORAL_LIGHT if i == 3 else SLATE_BG, border_color=BORDER, rounded=True)
        add_text(s10, 8.78, fy + 0.06, 3.86, 0.28, t, size=9.4, bold=True, color=NAVY)
        add_text(s10, 8.78, fy + 0.34, 3.86, 0.76, desc, size=8.6, color=TEXT_DARK)
    set_notes(
        s10,
        "Following Section 3.3 of the assignment, we also audit four honest failure categories: tiny 0.10%-area distant cars constrained by the 320x320 Nyquist resolution limit, global context hallucination on an unlabeled train-window interior, car-plus-bicycle distractor confusion, and classic negative transfer in Joint Baseline where an occluded school bus is segmented as a motorbike despite being detected as a bus."
    )

    # =========================================================================
    # SLIDE 11: CONTROLLED ABLATIONS & COMPUTATIONAL EFFICIENCY (DEEP-DIVE)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, 11, "10. Ablations & Cost", "Controlled Component Ablations & Uniform P0 Compute Benchmark", "Every module justified empirically under identical seed=42 & RTX 3050 BF16 conditions")

    add_text(s11, 0.42, 1.12, 12.48, 0.30, "A. Progressive Controlled Ablation Study (340 Train / 320 Val, Seed=42)", size=12, bold=True, color=NAVY)
    add_table(
        s11, 0.42, 1.44, 12.48, 2.74,
        ["Ablation Variant", "Params", "mAP@50", "mAP@75", "mIoU 4-fg", "mIoU 5", "Causal Takeaway"],
        [
            ["Joint Baseline (Hard Sharing, Static 1:1)", "24.29M", "77.88%", "50.68%", "83.23%", "85.60%", "Reference (Ep-80 seg drops to 82.34%)"],
            ["+ Global Smoothed DB-MTL Only", "24.29M", "77.19%", "—", "83.01%", "85.44%", "Global reweight without adapters hurts both"],
            ["+ Stage-Wise Aligned-DB-MTL Only", "24.29M", "77.98%", "49.44%", "83.16%", "85.55%", "Beats DB-MTL (+0.79% AP, 83.36% Ep80 seg)"],
            ["+ Adapters & Prob-Bi-CTFF (Static 1:1)", "24.68M", "78.65%", "—", "83.44%", "85.76%", "Decoupling immediately beats both baselines"],
            ["Stage-1 Bi-CTFF + DB-MTL + SegVerify", "24.68M", "79.99%", "51.95%", "83.59%", "85.90%", "Strong score verify, modest AP@75 (+1.27%)"],
            ["Stage-2 ConvFC RoI (518K) + DB-MTL", "25.22M", "80.09%", "50.10%", "83.95%", "86.15%", "518K FC overfits @ Ep24 (-8.16% AP@75)"],
            ["DualBridge-MTL + Global DB-MTL", "24.76M", "79.14%", "55.13%", "82.96%", "85.43%", "4.4K MaskProj jumps AP@75 +5.03% immediately"],
            ["DualBridge-MTL (Ours — Canonical)", "24.76M", "79.38%", "58.26%", "84.16%", "86.40%", "Best synergy: +1.20% mIoU4 & +3.13% AP75!"],
        ],
        col_widths=[3.15, 0.85, 0.90, 0.90, 0.96, 0.86, 4.86],
        font_size=8.4,
        highlight_rows=[7],
    )

    add_text(s11, 0.42, 4.34, 7.60, 0.30, "B. Uniform Full-Power (P0) Compute Benchmark (RTX 3050, 320×320)", size=12, bold=True, color=NAVY)
    add_table(
        s11, 0.42, 4.66, 7.65, 2.34,
        ["Model", "Params", "GFLOPs", "B1 ms", "B1 FPS", "B8 FPS"],
        [
            ["Separate Det + Seg (2 Models)", "45.58M", "54.24", "16.48", "60.7", "96.2"],
            ["Joint Baseline (Hard Sharing)", "24.29M", "39.28", "11.73", "85.2", "125.0"],
            ["Stage-1 Bi-CTFF (v3)", "24.68M", "39.80", "13.22", "75.7", "108.9"],
            ["Stage-2 ConvFC RoI (518K)", "25.22M", "40.51", "17.32", "57.7", "81.0"],
            ["DualBridge-MTL (Ours)", "24.76M", "40.51", "16.92", "59.1", "82.4"],
        ],
        col_widths=[2.85, 0.96, 0.96, 0.96, 0.96, 0.96],
        font_size=8.8,
        highlight_rows=[4],
    )

    add_rect(s11, 8.26, 4.66, 4.64, 2.34, GREEN_LIGHT, border_color=GREEN, border_pt=1.2, rounded=True)
    add_text(s11, 8.42, 4.76, 4.32, 0.30, "Efficiency & Negative-Result Summary", size=11, bold=True, color=GREEN)
    add_bullets(
        s11, 8.42, 5.10, 4.32, 1.84,
        [
            ("45.7% Smaller & 25.3% Less Compute:", "24.76M / 40.51 GFLOPs vs 45.58M / 54.24 GFLOPs for separate models — running real-time at 59.1 FPS."),
            ("Honest Negative Findings:", "We also tested SharedFPN (-2.39% car AP), DW-3×3+SE adapters (-3.15% mIoU), and 518K ConvFC (-8.16% AP@75) — proving why every canonical choice won."),
        ],
        size=9.1, space_after=5,
    )
    set_notes(
        s11,
        "This slide summarizes our complete controlled ablation matrix and uniform full-power RTX 3050 benchmark. Every single design choice is backed by an empirical A/B test, including honest negative results such as shared FPN, spatial-channel SE adapters, and the 518K ConvFC head. DualBridge-MTL saves 45.7% of parameters and 25.3% of FLOPs over two separate models while running at 59.1 FPS real-time."
    )

    # =========================================================================
    # SLIDE 12: CONCLUSIONS, ANSWERS TO Q1/Q2 & TEAM DIVISION OF WORK
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, 12, "11. Conclusion & Team", "Key Conclusions, PDF Compliance & Group Division of Work", "Fully reproducible codebase (8/8 unit tests PASS) · Thank you for listening!")

    # Top: Direct Answers to the 2 Assignment Questions
    add_rect(s12, 0.42, 1.16, 6.14, 2.26, CORAL_LIGHT, border_color=CORAL, border_pt=1.2, rounded=True)
    add_text(s12, 0.58, 1.24, 5.82, 0.30, "Answer to Q1: Is Naive Joint Training Better or Worse?", size=11.5, bold=True, color=CORAL)
    add_bullets(
        s12, 0.58, 1.58, 5.82, 1.76,
        [
            ("Worse on Segmentation & Strict Localization:", "Hard sharing with static 1:1 loss causes -2.11% classic / -1.01% Ep-80 strong segmentation drop and -0.86% mAP@0.75 blur vs single-task."),
            ("Root Mechanism:", "Deep stage C5 suffers 27.5% directional conflict and up to 17× detection gradient dominance."),
        ],
        size=9.8, space_after=5,
    )

    add_rect(s12, 6.76, 1.16, 6.14, 2.26, GREEN_LIGHT, border_color=GREEN, border_pt=1.2, rounded=True)
    add_text(s12, 6.92, 1.24, 5.82, 0.30, "Answer to Q2: Under What Design Is Joint Training Better?", size=11.5, bold=True, color=GREEN)
    add_bullets(
        s12, 6.92, 1.58, 5.82, 1.76,
        [
            ("Decouple + Bridge + Dual-Refine + Stage-Align:", "DualBridge-MTL beats BOTH single-task models & BOTH joint baselines across all 4/4 Det & 4/4 Seg classes."),
            ("Headline Win:", "79.38% AP50 (+1.50%/+2.01%), 58.26% AP75 (+7.58%), 84.16% mIoU4 (+0.93%/+3.80%), -45.7% params, 59.1 FPS!"),
        ],
        size=9.8, space_after=5,
    )

    # Team Division of Work Cards
    add_text(s12, 0.42, 3.60, 12.48, 0.30, "Group Division of Work (School of Computer Science, NUIST)", size=12.5, bold=True, color=NAVY)
    members = [
        (
            "Abdullah Al Rakib (Du Guangzhi)",
            f"Student ID: {RAKIB_ID}  ·  Team Lead",
            "Architecture Design & Multi-Task Optimization",
            "Formulated DualBridge-MTL; implemented ResNet-34 backbone, MTLoRA C3–C5 adapters, Bi-CTFF, DetBoxSegRefiner, 4.4K MaskProjBoxRefiner, and 2-pass Stage-Wise Aligned-DB-MTL; led gradient conflict analysis & report synthesis.",
            NAVY,
        ),
        (
            "Riaz",
            f"Student ID: {RIAZ_ID}",
            "Data Pipeline, Baselines & Benchmarking",
            "Built & verified PASCAL VOC 2012 4-class filtering, frozen 340/320 manifest, and synchronized 320×320 transforms; trained single-task, classic regular, and strong joint baselines; ran uniform P0 compute benchmarks & 8/8 unit tests.",
            TEAL,
        ),
        (
            "Kashmeri Diba",
            f"Student ID: {DIBA_ID}",
            "Literature, Ablations, Visuals & Slides",
            "Conducted 2023–2026 venue audit (MTLoRA, BridgeNet, DB-MTL, Aligned-MTL, ALLNet); executed 6 controlled ablations & mAP@0.75 localization audit; produced fig0–fig5, 4-archetype failure gallery, and presentation deck.",
            AMBER,
        ),
    ]
    for i, (name, sid, role, desc, col) in enumerate(members):
        mx = 0.42 + i * 4.24
        add_rect(s12, mx, 3.96, 4.02, 2.30, CARD_BG, border_color=col, border_pt=1.4, rounded=True)
        add_rect(s12, mx, 3.96, 4.02, 0.09, col)
        add_text(s12, mx + 0.14, 4.10, 3.74, 0.30, name, size=11.5, bold=True, color=NAVY)
        add_text(s12, mx + 0.14, 4.40, 3.74, 0.24, sid, size=9.2, bold=True, color=col)
        add_text(s12, mx + 0.14, 4.66, 3.74, 0.26, role, size=9.5, italic=True, color=TEXT_MUTED)
        add_text(s12, mx + 0.14, 4.96, 3.74, 1.24, desc, size=8.8, color=TEXT_DARK)

    # Bottom reproducibility bar
    add_rect(s12, 0.42, 6.40, 12.48, 0.62, NAVY_DEEP, rounded=True)
    add_text(
        s12, 0.62, 6.48, 12.08, 0.46,
        "100% Reproducible Package (CV_MultiTask_VOC2012/):   bash scripts/run_all_experiments.sh   |   python -m unittest discover -s tests -v (8/8 OK)   |   Questions Welcome!",
        size=10.2, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    set_notes(
        s12,
        "To conclude: naive hard sharing degrades segmentation and strict localization because of deep C5 representation entanglement and 17x gradient dominance. DualBridge-MTL resolves all three conflict sources with only 0.47M extra parameters, achieving strict all-class Pareto dominance at 59.1 FPS real-time. All code, frozen manifests, unit tests, and figures are fully reproducible. Thank you — we welcome your questions!"
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved 12-slide presentation to {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build_deck()
