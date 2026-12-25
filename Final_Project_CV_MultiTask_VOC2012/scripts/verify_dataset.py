"""Verify the filtered PASCAL VOC 2012 multi-task dataset and save GT sanity visualizations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
from src.data.prepare_voc import prepare_voc_manifest
from src.utils.seed import seed_everything


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert ImageNet-normalized [3, H, W] tensor back to uint8 RGB [H, W, 3]."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    arr = tensor.detach().cpu().numpy() * std + mean
    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.transpose(arr, (1, 2, 0))


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert class-ID segmentation mask [H, W] into RGB color visualization."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in SEG_PALETTE_RGB.items():
        rgb[mask == cls_id] = color
    return rgb


def plot_sanity_grid(
    dataset: VOCMultiTaskDataset,
    indices: list[int],
    title: str,
    save_path: Path,
) -> None:
    """Render a 2-column (RGB+Boxes | RGB+Mask overlay) grid for visual alignment verification."""
    n = len(indices)
    fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.2 * n), dpi=150)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(indices):
        sample = dataset[idx]
        rgb = denormalize_image(sample["image"])
        mask = sample["mask"].numpy()
        boxes = sample["boxes"].numpy()
        labels = sample["labels"].numpy()
        difficult = sample["difficult"].numpy()
        mask_rgb = colorize_mask(mask)

        # Blend mask onto RGB (keep foreground classes vibrant, darken background slightly)
        fg = (mask > 0) & (mask != IGNORE_INDEX)
        overlay = rgb.copy().astype(np.float32)
        overlay[fg] = 0.45 * overlay[fg] + 0.55 * mask_rgb[fg].astype(np.float32)
        overlay[mask == IGNORE_INDEX] = 0.35 * overlay[mask == IGNORE_INDEX] + 0.65 * 255.0
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        # Col 0: Image + GT Detection Boxes
        ax0 = axes[row, 0]
        ax0.imshow(rgb)
        for box, lbl, diff in zip(boxes, labels, difficult):
            x1, y1, x2, y2 = box
            color = DET_COLORS_HEX[int(lbl)]
            ls = "--" if diff == 1 else "-"
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor=color, facecolor="none", linestyle=ls
            )
            ax0.add_patch(rect)
            tag = f"{DET_CLASSES[int(lbl)]}" + ("*" if diff == 1 else "")
            ax0.text(
                x1 + 2,
                max(10, y1 - 3),
                tag,
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": color, "alpha": 0.85, "pad": 1.2, "edgecolor": "none"},
            )
        ax0.set_title(f"{sample['image_id']} | GT Boxes ({len(boxes)})", fontsize=9)
        ax0.axis("off")

        # Col 1: Remapped 5-Class Mask
        ax1 = axes[row, 1]
        ax1.imshow(mask_rgb)
        uniq = sorted(int(u) for u in np.unique(mask))
        ax1.set_title(f"GT Mask IDs: {uniq}", fontsize=9)
        ax1.axis("off")

        # Col 2: Joint Overlay (Boxes + Mask)
        ax2 = axes[row, 2]
        ax2.imshow(overlay)
        for box, lbl in zip(boxes, labels):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor=DET_COLORS_HEX[int(lbl)], facecolor="none"
            )
            ax2.add_patch(rect)
        ax2.set_title("Joint Alignment Check (320×320)", fontsize=9)
        ax2.axis("off")

    legend_handles = [
        patches.Patch(color=np.asarray(SEG_PALETTE_RGB[i]) / 255.0, label=f"{i}: {name}")
        for i, name in enumerate(SEG_CLASSES)
    ] + [patches.Patch(color=np.asarray(SEG_PALETTE_RGB[255]) / 255.0, label="255: void")]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6, frameon=True, fontsize=8.5)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0.03, 1, 0.985])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def pick_diverse_indices(records: list[dict]) -> list[int]:
    """Pick 4 sample indices covering car, bus, motorbike, and train (preferring multi-class scenes)."""
    chosen: list[int] = []
    for target in DET_CLASSES:
        for i, rec in enumerate(records):
            if i not in chosen and target in rec["present_classes"] and len(rec["boxes"]) >= 1:
                chosen.append(i)
                break
    return chosen


def main() -> None:
    seed_everything(42)
    voc_root = PROJECT_ROOT / "data" / "VOCdevkit" / "VOC2012"
    manifest_path = PROJECT_ROOT / "manifests" / "voc2012_4class_splits.json"
    fig_dir = PROJECT_ROOT / "outputs" / "figures"

    manifest = prepare_voc_manifest(voc_root, manifest_path)

    print("=" * 72)
    print("PASCAL VOC 2012 (4-CLASS VEHICLE SUBSET) AUDIT SUMMARY")
    print("=" * 72)
    for split_name in ("train", "val"):
        s = manifest["summary"][split_name]
        print(f"\n[{split_name.upper()}] {s['filtered_images']} / {s['total_voc_seg_images']} VOC-Seg images")
        print(f"  Images per class       : {s['images_per_class']}")
        print(f"  Total boxes per class  : {s['total_boxes_per_class']}")
        print(f"  Non-difficult boxes    : {s['non_difficult_boxes_per_class']}")
        print(f"  Pixel ratios (%)       : { {k: round(v * 100, 2) for k, v in s['pixel_ratios'].items()} }")
        print(f"  Edge cases             : { {k: v['count'] for k, v in s['edge_cases'].items()} }")
        for k, v in s["edge_cases"].items():
            if v["count"] > 0:
                print(f"    -> {k}: {v['ids'][:10]}")

    train_ds = VOCMultiTaskDataset(voc_root, manifest_path, split="train", img_size=320, is_train=True)
    val_ds = VOCMultiTaskDataset(voc_root, manifest_path, split="val", img_size=320, is_train=False)

    # Full scan over validation set to verify tensor shapes, valid mask values, and box bounds
    valid_mask_vals = {0, 1, 2, 3, 4, IGNORE_INDEX}
    for i in range(len(val_ds)):
        item = val_ds[i]
        assert item["image"].shape == (3, 320, 320), f"Bad image shape at val[{i}]"
        assert item["mask"].shape == (320, 320), f"Bad mask shape at val[{i}]"
        uniq = set(int(x) for x in torch.unique(item["mask"]).tolist())
        assert uniq.issubset(valid_mask_vals), f"Invalid mask values {uniq} at val[{i}]"
        if len(item["boxes"]) > 0:
            b = item["boxes"]
            assert (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all()
            assert (b[:, 2] <= 320.0).all() and (b[:, 3] <= 320.0).all()
            assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()

    print(f"\nValidated all {len(val_ds)} validation samples cleanly (shapes, mask IDs, box bounds).")

    train_indices = pick_diverse_indices(train_ds.records)
    val_indices = pick_diverse_indices(val_ds.records)

    plot_sanity_grid(
        train_ds,
        train_indices,
        title="PASCAL VOC 2012 Train (Augmented 320×320): Synchronized Boxes & 5-Class Masks",
        save_path=fig_dir / "sanity_train_augmented.png",
    )
    plot_sanity_grid(
        val_ds,
        val_indices,
        title="PASCAL VOC 2012 Validation (Deterministic 320×320): Ground Truth Boxes & Masks",
        save_path=fig_dir / "sanity_val_gt.png",
    )
    print(f"Saved visual sanity checks to {fig_dir}/sanity_train_augmented.png and sanity_val_gt.png")

    # Save concise summary JSON for report tables
    summary_out = PROJECT_ROOT / "outputs" / "tables" / "dataset_summary.json"
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as f:
        json.dump(manifest["summary"], f, indent=2)
    print(f"Saved dataset summary table to {summary_out}")


if __name__ == "__main__":
    main()
