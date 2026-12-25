"""Aggregate results, export comparison tables, and generate publication-grade analysis figures."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.constants import (
    DET_CLASSES,
    DET_COLORS_HEX,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEG_CLASSES,
    SEG_PALETTE_RGB,
)
from src.data.dataset import VOCMultiTaskDataset
from src.models.multitask_net import build_model_from_config
from src.utils.config import load_config

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

DEFAULT_EXPERIMENTS = [
    "det_only",
    "seg_only",
    "joint_baseline",
    "ablation_dbmtl",
    "ablation_aligned_dbmtl",
    "ablation_arch",
    "joint_improved_v3",
    "joint_improved_v4",
    "ablation_dualbridge_dbmtl",
    "dualbridge_mtl",
]

DISPLAY_LABELS = {
    "det_only": "Detection Only (P2–P5 + QFL)",
    "seg_only": "Segmentation Only (PPM-UNet + C1)",
    "joint_baseline": "Joint Baseline (Hard Sharing, Static 1:1)",
    "ablation_dbmtl": "Ablation: + Global Smoothed DB-MTL",
    "ablation_aligned_dbmtl": "Ablation: + Stage-Wise Aligned-DB-MTL",
    "ablation_arch": "Ablation: + Adapters & Prob-Bi-CTFF (Static 1:1)",
    "joint_improved_v3": "Ablation: Stage-1 Bi-CTFF + DB-MTL + SegVerify",
    "joint_improved_v4": "Ablation: Stage-2 ConvFC RoI (518K) + DB-MTL",
    "ablation_dualbridge_dbmtl": "Ablation: DualBridge-MTL + Global DB-MTL",
    "dualbridge_mtl": "DualBridge-MTL (Ours — Canonical)",
}

SHORT_LABELS = {
    "det_only": "Det Only",
    "seg_only": "Seg Only",
    "joint_baseline": "Joint Baseline",
    "ablation_dbmtl": "+DB-MTL Only",
    "ablation_aligned_dbmtl": "+Aligned-DB-MTL",
    "ablation_arch": "+Adapters+Bi-CTFF",
    "joint_improved_v3": "Stage-1 Bi-CTFF",
    "joint_improved_v4": "Stage-2 ConvFC",
    "ablation_dualbridge_dbmtl": "DualBridge (DB-MTL)",
    "dualbridge_mtl": "DualBridge-MTL (Ours)",
}

EXP_COLORS = {
    "det_only": "#457B9D",
    "seg_only": "#6D597A",
    "joint_baseline": "#E76F51",
    "ablation_dbmtl": "#52B788",
    "ablation_aligned_dbmtl": "#2A9D8F",
    "ablation_arch": "#F4A261",
    "joint_improved_v3": "#E9C46A",
    "joint_improved_v4": "#8D99AE",
    "ablation_dualbridge_dbmtl": "#577590",
    "dualbridge_mtl": "#1D3557",
}


def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    arr = img_tensor.detach().cpu().numpy() * std + mean
    return np.transpose(np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8), (1, 2, 0))


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, col in SEG_PALETTE_RGB.items():
        rgb[mask == cls_id] = col
    return rgb


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    mask_rgb = colorize_mask(mask).astype(np.float32)
    out = rgb.astype(np.float32).copy()
    fg = (mask > 0) & (mask != IGNORE_INDEX)
    out[fg] = (1.0 - alpha) * out[fg] + alpha * mask_rgb[fg]
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_boxes(
    ax: plt.Axes,
    rgb: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray | None = None,
    difficult: np.ndarray | None = None,
    score_thresh: float = 0.35,
) -> None:
    ax.imshow(rgb)
    for idx in range(len(boxes)):
        if scores is not None and float(scores[idx]) < score_thresh:
            continue
        x1, y1, x2, y2 = boxes[idx]
        lbl = int(labels[idx])
        color = DET_COLORS_HEX[lbl]
        is_diff = difficult is not None and int(difficult[idx]) == 1
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.0,
            edgecolor=color,
            facecolor="none",
            linestyle="--" if is_diff else "-",
        )
        ax.add_patch(rect)
        if scores is not None:
            txt = f"{DET_CLASSES[lbl]} {scores[idx]:.2f}"
        else:
            txt = f"{DET_CLASSES[lbl]}" + ("*" if is_diff else "")
        ax.text(
            x1 + 2,
            max(10, y1 - 3),
            txt,
            color="white",
            fontsize=7.2,
            fontweight="bold",
            bbox={"facecolor": color, "alpha": 0.85, "pad": 1.0, "edgecolor": "none"},
        )
    ax.axis("off")


def load_histories(log_dir: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    histories: dict[str, dict[str, Any]] = {}
    for name in names:
        path = log_dir / f"{name}_history.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                histories[name] = json.load(f)
    return histories


def export_comparison_tables(histories: dict[str, dict[str, Any]], table_dir: Path) -> list[dict[str, Any]]:
    table_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    st_det = histories["det_only"]["best_val_metrics"]["det"]["mAP50"] * 100.0 if "det_only" in histories else None
    st_seg = histories["seg_only"]["best_val_metrics"]["seg"]["mIoU_fg4"] * 100.0 if "seg_only" in histories else None
    jb_det = histories["joint_baseline"]["best_val_metrics"]["det"]["mAP50"] * 100.0 if "joint_baseline" in histories else None
    jb_seg = histories["joint_baseline"]["best_val_metrics"]["seg"]["mIoU_fg4"] * 100.0 if "joint_baseline" in histories else None

    for name, h in histories.items():
        m = h["best_val_metrics"]
        det = m.get("det", {})
        seg = m.get("seg", {})
        spd = m.get("speed", {})
        params_m = h["param_counts"]["total"] / 1e6

        map50 = round(det["mAP50"] * 100, 2) if det else None
        miou4 = round(seg["mIoU_fg4"] * 100, 2) if seg else None
        miou5 = round(seg["mIoU_all5"] * 100, 2) if seg else None
        avg_mtl = round(0.5 * (map50 + miou4), 2) if (map50 is not None and miou4 is not None) else None

        row = {
            "experiment": name,
            "label": DISPLAY_LABELS.get(name, name),
            "params_M": round(params_m, 2),
            "fps": spd.get("fps"),
            "ms_per_img": spd.get("ms_per_img"),
            "best_epoch": h["best_epoch"],
            "train_sec": h["total_train_sec"],
            "mAP50": map50,
            "delta_map_vs_st": round(map50 - st_det, 2) if (map50 is not None and st_det is not None) else None,
            "delta_map_vs_jb": round(map50 - jb_det, 2) if (map50 is not None and jb_det is not None) else None,
            "ap_car": round(det["per_class_ap50"]["car"] * 100, 2) if det else None,
            "ap_bus": round(det["per_class_ap50"]["bus"] * 100, 2) if det else None,
            "ap_motorbike": round(det["per_class_ap50"]["motorbike"] * 100, 2) if det else None,
            "ap_train": round(det["per_class_ap50"]["train"] * 100, 2) if det else None,
            "mIoU_fg4": miou4,
            "delta_miou_vs_st": round(miou4 - st_seg, 2) if (miou4 is not None and st_seg is not None) else None,
            "delta_miou_vs_jb": round(miou4 - jb_seg, 2) if (miou4 is not None and jb_seg is not None) else None,
            "mIoU_all5": miou5,
            "avg_mtl": avg_mtl,
            "iou_bg": round(seg["per_class_iou"]["background"] * 100, 2) if seg else None,
            "iou_car": round(seg["per_class_iou"]["car"] * 100, 2) if seg else None,
            "iou_bus": round(seg["per_class_iou"]["bus"] * 100, 2) if seg else None,
            "iou_motorbike": round(seg["per_class_iou"]["motorbike"] * 100, 2) if seg else None,
            "iou_train": round(seg["per_class_iou"]["train"] * 100, 2) if seg else None,
        }
        rows.append(row)

    with (table_dir / "comparison_table.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    if rows:
        with (table_dir / "comparison_table.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        md_lines = [
            "| Method | Params (M) | car AP | bus AP | moto AP | train AP | **mAP@0.5** (ΔJB) | car IoU | bus IoU | moto IoU | train IoU | **mIoU 4-fg** (ΔJB) | mIoU 5-all | **Avg** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def _fmt(val: Any) -> str:
            return "—" if val is None else f"{val:.2f}"

        def _fmt_d(val: Any, d: Any) -> str:
            if val is None:
                return "—"
            if d is None:
                return f"**{val:.2f}**"
            return f"**{val:.2f}** ({d:+.2f})"

        for r in rows:
            md_lines.append(
                f"| {r['label']} | {r['params_M']:.2f} | "
                f"{_fmt(r['ap_car'])} | {_fmt(r['ap_bus'])} | {_fmt(r['ap_motorbike'])} | {_fmt(r['ap_train'])} | "
                f"{_fmt_d(r['mAP50'], r['delta_map_vs_jb'])} | "
                f"{_fmt(r['iou_car'])} | {_fmt(r['iou_bus'])} | {_fmt(r['iou_motorbike'])} | {_fmt(r['iou_train'])} | "
                f"{_fmt_d(r['mIoU_fg4'], r['delta_miou_vs_jb'])} | {_fmt(r['mIoU_all5'])} | **{_fmt(r['avg_mtl'])}** |"
            )
        (table_dir / "comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return rows


def plot_learning_curves(histories: dict[str, dict[str, Any]], fig_dir: Path, best_joint_name: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)
    curve_keys = [
        k for k in ("det_only", "seg_only", "joint_baseline", "ablation_aligned_dbmtl", "ablation_arch", best_joint_name)
        if k in histories
    ]

    for name in curve_keys:
        h = histories[name]
        epochs_det, maps = [], []
        epochs_seg, mious = [], []
        for rec in h["history"]:
            v = rec.get("val")
            if not v:
                continue
            if "mAP50" in v:
                epochs_det.append(rec["epoch"])
                maps.append(v["mAP50"] * 100.0)
            if "mIoU_fg4" in v:
                epochs_seg.append(rec["epoch"])
                mious.append(v["mIoU_fg4"] * 100.0)

        col = EXP_COLORS.get(name, "#333333")
        is_primary = name in ("det_only", "seg_only", "joint_baseline", best_joint_name)
        lw = 2.6 if is_primary else 1.5
        ls = "-" if is_primary else "--"
        alpha = 1.0 if is_primary else 0.72
        lbl = SHORT_LABELS.get(name, name)

        if epochs_det:
            ax1.plot(epochs_det, maps, label=lbl, color=col, linewidth=lw, linestyle=ls, alpha=alpha)
        if epochs_seg:
            ax2.plot(epochs_seg, mious, label=lbl, color=col, linewidth=lw, linestyle=ls, alpha=alpha)

    ax1.set_title("(a) Validation Detection mAP@0.5 Trajectory", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("mAP@0.5 (%)")
    ax1.set_ylim(25, 85)
    ax1.legend(frameon=True, fontsize=8.2, loc="lower right")

    ax2.set_title("(b) Validation Segmentation mIoU (4-Class FG) Trajectory", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mIoU (%)")
    ax2.set_ylim(45, 88)
    ax2.legend(frameon=True, fontsize=8.2, loc="lower right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(fig_dir / f"fig1_learning_curves.{ext}", dpi=200)
    plt.close(fig)


def plot_per_class_bars(histories: dict[str, dict[str, Any]], fig_dir: Path, best_joint_name: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=200)
    x = np.arange(len(DET_CLASSES) + 1)
    xlabels = [*DET_CLASSES, "Mean"]

    det_models = [m for m in ("det_only", "joint_baseline", best_joint_name) if m in histories]
    seg_models = [m for m in ("seg_only", "joint_baseline", best_joint_name) if m in histories]

    w = 0.25
    for i, m in enumerate(det_models):
        d = histories[m]["best_val_metrics"]["det"]
        vals = [d["per_class_ap50"][c] * 100.0 for c in DET_CLASSES] + [d["mAP50"] * 100.0]
        bars = ax1.bar(
            x + (i - (len(det_models) - 1) / 2) * w,
            vals,
            width=w,
            label=SHORT_LABELS.get(m, m),
            color=EXP_COLORS.get(m),
        )
        for b in bars:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.7,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if m == best_joint_name else "normal",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylim(48, 102)
    ax1.set_ylabel("AP@0.5 (%)")
    ax1.set_title("(a) Detection: Per-Class AP@0.5 & Mean", fontweight="bold", pad=10)
    ax1.legend(frameon=True, fontsize=8.3, loc="upper left", ncol=1)

    for i, m in enumerate(seg_models):
        s = histories[m]["best_val_metrics"]["seg"]
        vals = [s["per_class_iou"][c] * 100.0 for c in DET_CLASSES] + [s["mIoU_fg4"] * 100.0]
        bars = ax2.bar(
            x + (i - (len(seg_models) - 1) / 2) * w,
            vals,
            width=w,
            label=SHORT_LABELS.get(m, m),
            color=EXP_COLORS.get(m),
        )
        for b in bars:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.7,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if m == best_joint_name else "normal",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylim(64, 98)
    ax2.set_ylabel("IoU (%)")
    ax2.set_title("(b) Segmentation: Per-Class IoU & 4-Class FG mIoU", fontweight="bold", pad=10)
    ax2.legend(frameon=True, fontsize=8.3, loc="upper right", ncol=1)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(fig_dir / f"fig2_per_class_comparison.{ext}", dpi=200)
    plt.close(fig)


def plot_gradient_conflict_analysis(
    histories: dict[str, dict[str, Any]],
    fig_dir: Path,
    best_joint_name: str,
) -> dict[str, Any]:
    """Generate 3-panel stage-wise C2..C5 gradient conflict & norm-imbalance figure."""
    candidate_keys = ["joint_baseline", "ablation_aligned_dbmtl", best_joint_name]
    joint_keys = []
    for k in candidate_keys:
        if k in histories and k not in joint_keys:
            joint_keys.append(k)
    if not joint_keys:
        return {}

    stages = ["C2", "C3", "C4", "C5"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), dpi=200)
    summary_stats: dict[str, Any] = {}

    x = np.arange(len(stages))
    w = 0.26 if len(joint_keys) == 3 else 0.34
    for i, key in enumerate(joint_keys):
        telem_eps = [r["grad_telemetry"] for r in histories[key]["history"] if "grad_telemetry" in r]
        if not telem_eps:
            continue
        mean_cos = [float(np.mean([t[s]["cos"] for t in telem_eps])) for s in stages]
        mean_conf = [float(np.mean([t[s]["conflict"] * 100.0 for t in telem_eps])) for s in stages]
        mean_nr = [float(np.mean([t[s]["norm_ratio_raw"] for t in telem_eps])) for s in stages]
        summary_stats[key] = {
            "stage_mean_cos": dict(zip(stages, [round(v, 4) for v in mean_cos])),
            "stage_conflict_pct": dict(zip(stages, [round(v, 2) for v in mean_conf])),
            "stage_norm_ratio_raw": dict(zip(stages, [round(v, 3) for v in mean_nr])),
            "overall_mean_cos": round(float(np.mean([t["overall"]["cos"] for t in telem_eps])), 4),
            "overall_conflict_pct": round(float(np.mean([t["overall"]["conflict"] * 100.0 for t in telem_eps])), 2),
            "overall_norm_ratio_raw": round(float(np.mean([t["overall"]["norm_ratio_raw"] for t in telem_eps])), 3),
        }

        bars = axes[0].bar(
            x + (i - (len(joint_keys) - 1) / 2) * w,
            mean_cos,
            width=w,
            label=SHORT_LABELS.get(key, key),
            color=EXP_COLORS.get(key),
        )
        for b in bars:
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.0025,
                f"{b.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

        bars_c = axes[1].bar(
            x + (i - (len(joint_keys) - 1) / 2) * w,
            mean_conf,
            width=w,
            label=SHORT_LABELS.get(key, key),
            color=EXP_COLORS.get(key),
        )
        for b in bars_c:
            axes[1].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.4,
                f"{b.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

        if key in ("joint_baseline", best_joint_name):
            eps = [r["epoch"] for r in histories[key]["history"] if "grad_telemetry" in r]
            nr_raw = [r["grad_telemetry"]["overall"]["norm_ratio_raw"] for r in histories[key]["history"] if "grad_telemetry" in r]
            axes[2].plot(
                eps,
                nr_raw,
                label=f"{SHORT_LABELS.get(key, key)} (raw)",
                color=EXP_COLORS.get(key),
                linewidth=1.8,
                alpha=0.85,
            )
            if key == best_joint_name:
                nr_eff = []
                for r in histories[key]["history"]:
                    t = r.get("grad_telemetry")
                    if not t:
                        continue
                    ew = t.get("effective_weights")
                    if ew and ew["scale_seg"] > 0:
                        eff = (ew["scale_det"] * t["overall"]["norm_det_raw"]) / max(
                            ew["scale_seg"] * t["overall"]["norm_seg_raw"], 1e-12
                        )
                        nr_eff.append(eff)
                if len(nr_eff) == len(eps):
                    axes[2].plot(
                        eps,
                        nr_eff,
                        label="DualBridge-MTL (effective after Aligned-DB)",
                        color="#2A9D8F",
                        linewidth=2.3,
                    )

    axes[0].axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["C2\n(stride 4)", "C3\n(stride 8)", "C4\n(stride 16)", "C5\n(stride 32)"])
    axes[0].set_ylim(0.0, 0.115)
    axes[0].set_ylabel("Mean Gradient Cosine Similarity")
    axes[0].set_title("(a) Stage-Wise Task Gradient Alignment", fontweight="bold", pad=8)
    axes[0].legend(frameon=True, fontsize=7.8, loc="upper right")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["C2", "C3", "C4", "C5"])
    axes[1].set_ylim(0.0, 36.5)
    axes[1].set_ylabel("Conflicting Steps (cos < 0) [%]")
    axes[1].set_title("(b) Stage-Wise Conflict Frequency", fontweight="bold", pad=8)
    axes[1].legend(frameon=True, fontsize=7.8, loc="upper right")

    axes[2].axhline(1.0, color="#264653", linewidth=1.3, linestyle="--", alpha=0.7, label="Ideal Balance (1.0)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel(r"$\|\nabla \mathcal{L}_{\mathrm{det}}\|_2 \,/\, \|\nabla \mathcal{L}_{\mathrm{seg}}\|_2$")
    axes[2].set_title("(c) Shared-Encoder Gradient Norm Imbalance", fontweight="bold", pad=8)
    axes[2].legend(frameon=True, fontsize=7.6, loc="upper left")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(fig_dir / f"fig3_gradient_conflict_analysis.{ext}", dpi=200)
    plt.close(fig)
    return summary_stats


@torch.no_grad()
def collect_validation_predictions(
    ckpt_dir: Path,
    model_names: list[str],
    val_ds: VOCMultiTaskDataset,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    from torch.utils.data import DataLoader
    from src.data.dataset import multitask_collate_fn

    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=multitask_collate_fn)
    amp_ok = device.type == "cuda" and torch.cuda.is_bf16_supported()
    all_preds: dict[str, list[dict[str, Any]]] = {}

    for name in model_names:
        ckpt_path = ckpt_dir / f"{name}_best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        cfg["model"]["pretrained"] = False
        model = build_model_from_config(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        eval_cfg = cfg["eval"]
        img_size = int(cfg["data"].get("img_size", 320))
        preds_list: list[dict[str, Any]] = []

        for batch in loader:
            imgs = batch["images"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                out = model(imgs)
            det_decoded = None
            if "det" in out and model.det_head is not None:
                sv_alpha = float(eval_cfg.get("seg_verify_alpha", 0.0))
                det_decoded = model.det_head.decode(
                    out["det"],
                    img_size=img_size,
                    score_thresh=float(eval_cfg.get("score_thresh", 0.05)),
                    nms_iou_thresh=float(eval_cfg.get("nms_iou_thresh", 0.5)),
                    max_dets_per_img=int(eval_cfg.get("max_dets_per_img", 100)),
                    seg_logits=out.get("seg") if sv_alpha > 0.0 else None,
                    seg_verify_alpha=sv_alpha,
                )
                if model.roi_refiner is not None and "p2_feat" in out and "seg" in out:
                    det_decoded = model.roi_refiner.refine_predictions(
                        p2_feat=out["p2_feat"],
                        seg_logits=out["seg"],
                        stage1_preds=det_decoded,
                        img_size=img_size,
                        nms_iou_thresh=float(eval_cfg.get("roi_nms_iou_thresh", 0.55)),
                        max_dets_per_img=int(eval_cfg.get("max_dets_per_img", 100)),
                        ref_score_weight=float(eval_cfg.get("roi_score_weight", 0.30)),
                    )
            seg_preds = out["seg"].argmax(dim=1).cpu().numpy().astype(np.uint8) if "seg" in out else None

            for b, img_id in enumerate(batch["image_ids"]):
                entry: dict[str, Any] = {"image_id": img_id}
                if det_decoded is not None:
                    entry["det"] = {
                        "boxes": det_decoded[b]["boxes"].cpu().numpy(),
                        "scores": det_decoded[b]["scores"].cpu().numpy(),
                        "labels": det_decoded[b]["labels"].cpu().numpy(),
                    }
                if seg_preds is not None:
                    entry["seg"] = seg_preds[b]
                preds_list.append(entry)

        all_preds[name] = preds_list
    return all_preds


def _image_seg_fg_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    valid = gt_mask != IGNORE_INDEX
    ious = []
    for c in range(1, 5):
        p = (pred_mask == c) & valid
        g = (gt_mask == c) & valid
        u = int(np.sum(p | g))
        if u > 0:
            ious.append(float(np.sum(p & g)) / float(u))
    return float(np.mean(ious)) if ious else 1.0


def _image_det_recall(
    pred_det: dict[str, np.ndarray],
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    gt_diff: np.ndarray,
    score_thresh: float = 0.35,
) -> tuple[float, int]:
    keep_gt = gt_diff == 0
    gb = gt_boxes[keep_gt]
    gl = gt_labels[keep_gt]
    if len(gb) == 0:
        return 1.0, 0

    keep_p = pred_det["scores"] >= score_thresh
    pb = pred_det["boxes"][keep_p]
    pl = pred_det["labels"][keep_p]

    hits = 0
    for box, lbl in zip(gb, gl):
        cand = pb[pl == lbl]
        if len(cand) == 0:
            continue
        ix1 = np.maximum(box[0], cand[:, 0])
        iy1 = np.maximum(box[1], cand[:, 1])
        ix2 = np.minimum(box[2], cand[:, 2])
        iy2 = np.minimum(box[3], cand[:, 3])
        inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
        a1 = (box[2] - box[0]) * (box[3] - box[1])
        a2 = (cand[:, 2] - cand[:, 0]) * (cand[:, 3] - cand[:, 1])
        iou = inter / np.maximum(a1 + a2 - inter, 1e-6)
        if np.max(iou) >= 0.5:
            hits += 1
    return float(hits) / float(len(gb)), len(gb)


def plot_visual_comparisons_and_failures(
    val_ds: VOCMultiTaskDataset,
    all_preds: dict[str, list[dict[str, Any]]],
    fig_dir: Path,
    table_dir: Path,
    best_joint_name: str,
) -> None:
    if "joint_baseline" not in all_preds or best_joint_name not in all_preds:
        return

    chosen: list[int] = []
    for target_cls in range(4):
        best_idx, best_gain = -1, -1e9
        for idx in range(len(val_ds)):
            if idx in chosen:
                continue
            sample = val_ds[idx]
            gt_l = sample["labels"].numpy()
            gt_d = sample["difficult"].numpy()
            if not np.any((gt_l == target_cls) & (gt_d == 0)):
                continue
            gt_m = sample["mask"].numpy()
            gb = sample["boxes"].numpy()
            base_seg = _image_seg_fg_iou(all_preds["joint_baseline"][idx]["seg"], gt_m)
            imp_seg = _image_seg_fg_iou(all_preds[best_joint_name][idx]["seg"], gt_m)
            base_rec, _ = _image_det_recall(all_preds["joint_baseline"][idx]["det"], gb, gt_l, gt_d)
            imp_rec, _ = _image_det_recall(all_preds[best_joint_name][idx]["det"], gb, gt_l, gt_d)
            gain = (imp_seg - base_seg) + 0.6 * (imp_rec - base_rec) + 0.35 * imp_seg + 0.25 * imp_rec
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx >= 0:
            chosen.append(best_idx)

    # Fig 4: 6-column comparison (GT Boxes | GT Mask | Joint Baseline Boxes | Joint Baseline Mask | Joint Improved Boxes | Joint Improved Mask)
    n = len(chosen)
    fig, axes = plt.subplots(n, 6, figsize=(16.8, 2.9 * n), dpi=180)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "GT Detection Boxes",
        "GT Segmentation Mask",
        "Joint Baseline (Boxes)",
        "Joint Baseline (Mask)",
        "Joint Improved (Boxes)",
        "Joint Improved (Mask)",
    ]
    for c_i, t in enumerate(col_titles):
        axes[0, c_i].set_title(t, fontsize=9.5, fontweight="bold")

    for r, idx in enumerate(chosen):
        sample = val_ds[idx]
        rgb = denormalize(sample["image"])
        gt_m = sample["mask"].numpy()
        gb = sample["boxes"].numpy()
        gl = sample["labels"].numpy()
        gd = sample["difficult"].numpy()

        b_det = all_preds["joint_baseline"][idx]["det"]
        b_seg = all_preds["joint_baseline"][idx]["seg"]
        i_det = all_preds[best_joint_name][idx]["det"]
        i_seg = all_preds[best_joint_name][idx]["seg"]

        b_iou = _image_seg_fg_iou(b_seg, gt_m) * 100.0
        i_iou = _image_seg_fg_iou(i_seg, gt_m) * 100.0

        draw_boxes(axes[r, 0], rgb, gb, gl, difficult=gd)
        axes[r, 0].text(4, 314, sample["image_id"], color="yellow", fontsize=7.5, fontweight="bold", bbox={"facecolor": "black", "alpha": 0.6, "pad": 1.2})
        axes[r, 1].imshow(overlay_mask(rgb, gt_m))
        axes[r, 1].axis("off")

        draw_boxes(axes[r, 2], rgb, b_det["boxes"], b_det["labels"], scores=b_det["scores"], score_thresh=0.35)
        axes[r, 3].imshow(overlay_mask(rgb, b_seg))
        axes[r, 3].text(4, 314, f"fg IoU: {b_iou:.1f}%", color="white", fontsize=7.5, fontweight="bold", bbox={"facecolor": "#E76F51", "alpha": 0.8, "pad": 1.2})
        axes[r, 3].axis("off")

        draw_boxes(axes[r, 4], rgb, i_det["boxes"], i_det["labels"], scores=i_det["scores"], score_thresh=0.35)
        axes[r, 5].imshow(overlay_mask(rgb, i_seg))
        axes[r, 5].text(4, 314, f"fg IoU: {i_iou:.1f}%", color="white", fontsize=7.5, fontweight="bold", bbox={"facecolor": "#1D3557", "alpha": 0.85, "pad": 1.2})
        axes[r, 5].axis("off")

    legend_handles = [
        patches.Patch(color=np.asarray(SEG_PALETTE_RGB[i]) / 255.0, label=f"{i}: {name}")
        for i, name in enumerate(SEG_CLASSES)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True, fontsize=9.0)
    plt.tight_layout(rect=[0, 0.035, 1, 0.99])
    for ext in ("png", "pdf"):
        plt.savefig(fig_dir / f"fig4_visual_comparisons.{ext}", dpi=180)
    plt.close(fig)

    # Automated 4-Category Failure Case Audit
    failure_cases: dict[str, dict[str, Any]] = {}
    used_ids: set[int] = set()

    # 1. Missed small object
    best_small = (-1, -1.0, "")
    for idx in range(len(val_ds)):
        sample = val_ds[idx]
        gb, gl, gd = sample["boxes"].numpy(), sample["labels"].numpy(), sample["difficult"].numpy()
        non_diff = gd == 0
        if not np.any(non_diff):
            continue
        areas = (gb[non_diff, 2] - gb[non_diff, 0]) * (gb[non_diff, 3] - gb[non_diff, 1]) / (320.0 * 320.0)
        if np.min(areas) > 0.04:
            continue
        rec, n_gt = _image_det_recall(all_preds[best_joint_name][idx]["det"], gb, gl, gd, score_thresh=0.35)
        if rec < 1.0:
            score = (1.0 - rec) + (0.04 - float(np.min(areas))) * 10.0 + 0.05 * n_gt
            if score > best_small[1]:
                best_small = (idx, score, f"Recall={rec*100:.0f}% (min box={np.min(areas)*100:.2f}% area)")
    if best_small[0] >= 0:
        used_ids.add(best_small[0])
        failure_cases["missed_small_object"] = {"idx": best_small[0], "image_id": val_ds[best_small[0]]["image_id"], "note": best_small[2]}

    # 2. Segmentation boundary overflow
    best_over = (-1, -1.0, "")
    for idx in range(len(val_ds)):
        if idx in used_ids:
            continue
        sample = val_ds[idx]
        gt_m = sample["mask"].numpy()
        pred_m = all_preds[best_joint_name][idx]["seg"]
        valid = gt_m != IGNORE_INDEX
        fp_px = int(np.sum((pred_m > 0) & (gt_m == 0) & valid))
        gt_fg = max(int(np.sum((gt_m > 0) & valid)), 1)
        ratio = fp_px / float(gt_fg)
        if fp_px > 1200 and ratio > best_over[1]:
            best_over = (idx, ratio, f"Overflow: {fp_px} FP fg px ({ratio*100:.0f}% of GT fg)")
    if best_over[0] >= 0:
        used_ids.add(best_over[0])
        failure_cases["seg_boundary_overflow"] = {"idx": best_over[0], "image_id": val_ds[best_over[0]]["image_id"], "note": best_over[2]}

    # 3. Det–Seg class inconsistency
    best_incon = (-1, -1.0, "")
    for idx in range(len(val_ds)):
        if idx in used_ids:
            continue
        det = all_preds[best_joint_name][idx]["det"]
        seg = all_preds[best_joint_name][idx]["seg"]
        for box, sc, lbl in zip(det["boxes"], det["scores"], det["labels"]):
            if sc < 0.35:
                continue
            x1, y1, x2, y2 = [int(np.clip(round(v), 0, 320)) for v in box]
            if x2 <= x1 + 4 or y2 <= y1 + 4:
                continue
            crop = seg[y1:y2, x1:x2]
            fg_crop = crop[crop > 0]
            if fg_crop.size < 40:
                continue
            vals, cnts = np.unique(fg_crop, return_counts=True)
            maj_seg_cls = int(vals[np.argmax(cnts)]) - 1
            if maj_seg_cls != int(lbl) and float(sc) > best_incon[1]:
                best_incon = (
                    idx,
                    float(sc),
                    f"Det='{DET_CLASSES[int(lbl)]}' ({sc:.2f}) vs Seg='{DET_CLASSES[maj_seg_cls]}'",
                )
    if best_incon[0] >= 0:
        used_ids.add(best_incon[0])
        failure_cases["det_seg_inconsistency"] = {"idx": best_incon[0], "image_id": val_ds[best_incon[0]]["image_id"], "note": best_incon[2]}

    # 4. Mutual task interference (single-task outperforms joint_baseline)
    best_inter = (-1, -1.0, "")
    if "seg_only" in all_preds and "det_only" in all_preds:
        for idx in range(len(val_ds)):
            if idx in used_ids:
                continue
            sample = val_ds[idx]
            gt_m = sample["mask"].numpy()
            gb, gl, gd = sample["boxes"].numpy(), sample["labels"].numpy(), sample["difficult"].numpy()
            s_only = _image_seg_fg_iou(all_preds["seg_only"][idx]["seg"], gt_m)
            s_base = _image_seg_fg_iou(all_preds["joint_baseline"][idx]["seg"], gt_m)
            d_only, _ = _image_det_recall(all_preds["det_only"][idx]["det"], gb, gl, gd, score_thresh=0.35)
            d_base, _ = _image_det_recall(all_preds["joint_baseline"][idx]["det"], gb, gl, gd, score_thresh=0.35)
            drop = (s_only - s_base) + 0.5 * (d_only - d_base)
            if drop > best_inter[1]:
                best_inter = (
                    idx,
                    drop,
                    f"Single→JointBase: seg {s_only*100:.0f}%→{s_base*100:.0f}%, rec {d_only*100:.0f}%→{d_base*100:.0f}%",
                )
    if best_inter[0] >= 0:
        used_ids.add(best_inter[0])
        failure_cases["mutual_task_interference"] = {"idx": best_inter[0], "image_id": val_ds[best_inter[0]]["image_id"], "note": best_inter[2]}

    with (table_dir / "failure_audit.json").open("w", encoding="utf-8") as f:
        json.dump(failure_cases, f, indent=2)

    if not failure_cases:
        return

    n_f = len(failure_cases)
    fig, axes = plt.subplots(n_f, 4, figsize=(13.0, 3.1 * n_f), dpi=180)
    if n_f == 1:
        axes = np.expand_dims(axes, axis=0)

    cat_titles = {
        "missed_small_object": "1. Missed Small Object",
        "seg_boundary_overflow": "2. Seg Boundary Overflow",
        "det_seg_inconsistency": "3. Det–Seg Class Mismatch",
        "mutual_task_interference": "4. Mutual Task Interference",
    }

    for r, (cat_key, info) in enumerate(failure_cases.items()):
        idx = info["idx"]
        sample = val_ds[idx]
        rgb = denormalize(sample["image"])
        gt_m = sample["mask"].numpy()
        gb, gl, gd = sample["boxes"].numpy(), sample["labels"].numpy(), sample["difficult"].numpy()

        model_key = "joint_baseline" if cat_key == "mutual_task_interference" else best_joint_name
        p_det = all_preds[model_key][idx]["det"]
        p_seg = all_preds[model_key][idx]["seg"]

        draw_boxes(axes[r, 0], rgb, gb, gl, difficult=gd)
        axes[r, 0].set_title(f"{cat_titles[cat_key]} ({info['image_id']})", fontsize=8.3, fontweight="bold")
        axes[r, 1].imshow(overlay_mask(rgb, gt_m))
        axes[r, 1].set_title("Ground Truth Mask", fontsize=8.3)
        axes[r, 1].axis("off")
        draw_boxes(axes[r, 2], rgb, p_det["boxes"], p_det["labels"], scores=p_det["scores"], score_thresh=0.35)
        axes[r, 2].set_title(info["note"], fontsize=7.6)
        axes[r, 3].imshow(overlay_mask(rgb, p_seg))
        axes[r, 3].set_title(f"Pred Mask ({SHORT_LABELS.get(model_key, model_key)})", fontsize=8.3)
        axes[r, 3].axis("off")

    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True, fontsize=8.8)
    plt.tight_layout(rect=[0, 0.032, 1, 0.99])
    for ext in ("png", "pdf"):
        plt.savefig(fig_dir / f"fig5_failure_cases.{ext}", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained checkpoints and generate report tables & figures.")
    parser.add_argument("--best-joint", type=str, default="dualbridge_mtl", help="Primary improved joint experiment name.")
    args = parser.parse_args()

    log_dir = PROJECT_ROOT / "outputs" / "logs"
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    fig_dir = PROJECT_ROOT / "outputs" / "figures"
    table_dir = PROJECT_ROOT / "outputs" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    histories = load_histories(log_dir, DEFAULT_EXPERIMENTS)
    if not histories:
        print("No training history JSON files found in outputs/logs/. Train models first.")
        return

    export_comparison_tables(histories, table_dir)
    print("\n=== QUANTITATIVE COMPARISON TABLE ===")
    print((table_dir / "comparison_table.md").read_text(encoding="utf-8"))

    best_joint = args.best_joint if args.best_joint in histories else list(histories.keys())[-1]
    plot_learning_curves(histories, fig_dir, best_joint)
    plot_per_class_bars(histories, fig_dir, best_joint)
    grad_stats = plot_gradient_conflict_analysis(histories, fig_dir, best_joint)
    if grad_stats:
        with (table_dir / "gradient_conflict_summary.json").open("w", encoding="utf-8") as f:
            json.dump(grad_stats, f, indent=2)
        print("\n=== STAGE-WISE GRADIENT CONFLICT SUMMARY ===")
        print(json.dumps(grad_stats, indent=2))

    base_cfg = load_config(PROJECT_ROOT / "configs" / "base.yaml")
    val_ds = VOCMultiTaskDataset(
        voc_root=(PROJECT_ROOT / base_cfg["data"]["voc_root"]).resolve(),
        manifest_path=(PROJECT_ROOT / base_cfg["data"]["manifest_path"]).resolve(),
        split="val",
        img_size=int(base_cfg["data"]["img_size"]),
        is_train=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_models = [m for m in ("det_only", "seg_only", "joint_baseline", best_joint) if (ckpt_dir / f"{m}_best.pt").exists()]
    all_preds = collect_validation_predictions(ckpt_dir, vis_models, val_ds, device)
    plot_visual_comparisons_and_failures(val_ds, all_preds, fig_dir, table_dir, best_joint)
    print(f"\nSaved all tables to {table_dir} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
