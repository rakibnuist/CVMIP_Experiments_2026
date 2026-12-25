"""Apples-to-apples computational cost benchmark (Params, GFLOPs, latency, FPS) for all models."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.multitask_net import build_model_from_config

MODELS_TO_BENCH = [
    ("det_only", "Detection Only (P2–P5 + QFL)"),
    ("seg_only", "Segmentation Only (PPM-UNet + C1)"),
    ("joint_baseline", "Joint Baseline (Hard Sharing)"),
    ("ablation_aligned_dbmtl", "Ablation: +Stage-Wise Aligned-DB-MTL"),
    ("ablation_arch", "Ablation: +Adapters & Prob-Bi-CTFF"),
    ("joint_improved_v3", "Ablation: Stage-1 Bi-CTFF + SegVerify"),
    ("joint_improved_v4", "Ablation: Stage-2 ConvFC RoI (518K)"),
    ("dualbridge_mtl", "DualBridge-MTL (Ours — Canonical)"),
]


def count_conv_linear_flops(model: nn.Module, input_tensor: torch.Tensor) -> float:
    """Count exact Conv2d + Linear FLOPs (2 * MACs) via PyTorch forward hooks."""
    total_flops = 0.0
    handles = []

    def conv_hook(mod: nn.Conv2d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_flops
        b, c_out, h_out, w_out = out.shape
        c_in = mod.in_channels
        kh, kw = mod.kernel_size
        groups = mod.groups
        macs = b * c_out * h_out * w_out * (c_in // groups) * kh * kw
        total_flops += 2.0 * float(macs)

    def linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_flops
        total_flops += 2.0 * float(out.numel() * mod.in_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    with torch.no_grad():
        model(input_tensor)

    for h in handles:
        h.remove()
    return total_flops


@torch.no_grad()
def benchmark_latency(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    iters: int = 40,
) -> tuple[float, float]:
    """Return (ms_per_img, fps) measured under identical BF16/CUDA conditions."""
    batch_size = int(x.shape[0])
    amp_ok = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for _ in range(warmup):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    total_imgs = batch_size * iters
    return (elapsed / total_imgs) * 1000.0, total_imgs / elapsed


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    table_dir = PROJECT_ROOT / "outputs" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    # Load a fixed real validation batch so dynamic components (DetBoxSegRefiner) see real detections
    from src.data.dataset import VOCMultiTaskDataset

    val_ds = VOCMultiTaskDataset(
        voc_root=PROJECT_ROOT / "data" / "VOCdevkit" / "VOC2012",
        manifest_path=PROJECT_ROOT / "manifests" / "voc2012_4class_splits.json",
        split="val",
        img_size=320,
        is_train=False,
    )
    real_imgs_8 = torch.stack([val_ds[i]["image"] for i in range(8)], dim=0).to(device)
    real_img_1 = real_imgs_8[:1].contiguous()

    rows: list[dict[str, Any]] = []

    for key, label in MODELS_TO_BENCH:
        ckpt_path = ckpt_dir / f"{key}_best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        cfg["model"]["pretrained"] = False
        model = build_model_from_config(cfg).to(device).eval()
        state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(state, strict=True)

        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        gflops = count_conv_linear_flops(model, real_img_1) / 1e9
        ms_b1, fps_b1 = benchmark_latency(model, real_img_1, device, warmup=10, iters=50)
        ms_b8, fps_b8 = benchmark_latency(model, real_imgs_8, device, warmup=5, iters=25)

        rows.append(
            {
                "experiment": key,
                "label": label,
                "params_M": round(params_m, 2),
                "gflops_320": round(gflops, 2),
                "b1_ms": round(ms_b1, 2),
                "b1_fps": round(fps_b1, 1),
                "b8_ms_per_img": round(ms_b8, 2),
                "b8_fps": round(fps_b8, 1),
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Add synthetic row for running separate single-task models sequentially
    det_r = next((r for r in rows if r["experiment"] == "det_only"), None)
    seg_r = next((r for r in rows if r["experiment"] == "seg_only"), None)
    if det_r and seg_r:
        sep_b1_ms = det_r["b1_ms"] + seg_r["b1_ms"]
        sep_b8_ms = det_r["b8_ms_per_img"] + seg_r["b8_ms_per_img"]
        rows.insert(
            2,
            {
                "experiment": "separate_det_plus_seg",
                "label": "Separate Det + Seg (2 Models)",
                "params_M": round(det_r["params_M"] + seg_r["params_M"], 2),
                "gflops_320": round(det_r["gflops_320"] + seg_r["gflops_320"], 2),
                "b1_ms": round(sep_b1_ms, 2),
                "b1_fps": round(1000.0 / sep_b1_ms, 1),
                "b8_ms_per_img": round(sep_b8_ms, 2),
                "b8_fps": round(1000.0 / sep_b8_ms, 1),
            },
        )

    with (table_dir / "compute_cost.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    md_lines = [
        "| Model | Params (M) | GFLOPs (320×320) | Batch-1 Latency (ms) | Batch-1 FPS | Batch-8 Throughput (FPS) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['label']} | {r['params_M']:.2f} | {r['gflops_320']:.2f} | "
            f"{r['b1_ms']:.2f} | {r['b1_fps']:.1f} | {r['b8_fps']:.1f} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    (table_dir / "compute_cost.md").write_text(md_text, encoding="utf-8")
    print("\n=== UNIFORM COMPUTATIONAL COST BENCHMARK ===")
    print(md_text)


if __name__ == "__main__":
    main()
