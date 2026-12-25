"""Unit tests for the PASCAL VOC 2012 4-class multi-task data pipeline."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.constants import IGNORE_INDEX, VOC_TO_SEG_LUT
from src.data.dataset import VOCMultiTaskDataset, build_dataloaders, multitask_collate_fn
from src.data.transforms import MultiTaskTransform
from src.utils.config import load_config
from src.utils.seed import seed_everything


class TestVOCMultiTaskDataPipeline(unittest.TestCase):
    def test_voc_to_seg_lut_mapping(self) -> None:
        self.assertEqual(int(VOC_TO_SEG_LUT[0]), 0)
        self.assertEqual(int(VOC_TO_SEG_LUT[7]), 1)    # car
        self.assertEqual(int(VOC_TO_SEG_LUT[6]), 2)    # bus
        self.assertEqual(int(VOC_TO_SEG_LUT[14]), 3)   # motorbike
        self.assertEqual(int(VOC_TO_SEG_LUT[19]), 4)   # train
        self.assertEqual(int(VOC_TO_SEG_LUT[255]), 255)  # void
        # Non-target foreground classes merged to background (0)
        for non_target in (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20):
            self.assertEqual(int(VOC_TO_SEG_LUT[non_target]), 0)

    def test_synchronized_horizontal_flip(self) -> None:
        # Synthetic 100x80 image with a bright box at [10, 20, 40, 60] matching mask region
        img_arr = np.zeros((80, 100, 3), dtype=np.uint8)
        mask_arr = np.zeros((80, 100), dtype=np.uint8)
        mask_arr[20:60, 10:40] = 1  # car

        img = Image.fromarray(img_arr, mode="RGB")
        mask = Image.fromarray(mask_arr, mode="L")
        boxes = np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32)
        labels = np.array([0], dtype=np.int64)
        difficult = np.array([0], dtype=np.int64)

        tfm = MultiTaskTransform(
            img_size=320,
            is_train=True,
            hflip_prob=1.0,
            scale_jitter_prob=0.0,
            color_jitter_prob=0.0,
        )
        out = tfm(img, mask, boxes, labels, difficult)
        out_mask = out["mask"].numpy()
        out_box = out["boxes"][0].numpy()

        # After hflip on width=100, [10, 40] -> [60, 90]; scaled by 3.2 -> [192, 288]
        # Vertically [20, 60] scaled by 4.0 -> [80, 240]
        np.testing.assert_allclose(out_box, np.array([192.0, 80.0, 288.0, 240.0]), atol=1e-4)
        ys, xs = np.where(out_mask == 1)
        self.assertEqual(int(xs.min()), 192)
        self.assertEqual(int(xs.max()), 287)
        self.assertEqual(int(ys.min()), 80)
        self.assertEqual(int(ys.max()), 239)

    def test_void_border_preserved_without_interpolation(self) -> None:
        img = Image.fromarray(np.full((120, 160, 3), 128, dtype=np.uint8), mode="RGB")
        mask_arr = np.zeros((120, 160), dtype=np.uint8)
        mask_arr[30:90, 40:120] = 2
        mask_arr[30:33, 40:120] = IGNORE_INDEX
        mask = Image.fromarray(mask_arr, mode="L")

        tfm = MultiTaskTransform(img_size=320, is_train=False)
        out = tfm(
            img,
            mask,
            np.array([[40.0, 30.0, 120.0, 90.0]], dtype=np.float32),
            np.array([1], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )
        uniq = set(int(v) for v in torch.unique(out["mask"]).tolist())
        self.assertEqual(uniq, {0, 2, IGNORE_INDEX})

    def test_synchronized_scale_jitter_alignment(self) -> None:
        seed_everything(123)
        # Create a 200x160 synthetic image with a single exact rectangle for both box and mask
        img = Image.fromarray(np.zeros((160, 200, 3), dtype=np.uint8), mode="RGB")
        mask_arr = np.zeros((160, 200), dtype=np.uint8)
        mask_arr[40:120, 60:140] = 3  # motorbike
        mask = Image.fromarray(mask_arr, mode="L")
        boxes = np.array([[60.0, 40.0, 140.0, 120.0]], dtype=np.float32)
        labels = np.array([2], dtype=np.int64)
        difficult = np.array([0], dtype=np.int64)

        for scale_range in ((0.75, 0.85), (1.15, 1.25)):
            tfm = MultiTaskTransform(
                img_size=320,
                is_train=True,
                hflip_prob=0.5,
                scale_jitter_prob=1.0,
                scale_range=scale_range,
                color_jitter_prob=0.0,
            )
            out = tfm(img, mask, boxes, labels, difficult)
            out_mask = out["mask"].numpy()
            self.assertEqual(len(out["boxes"]), 1)
            bx1, by1, bx2, by2 = out["boxes"][0].numpy()
            ys, xs = np.where(out_mask == 3)
            self.assertGreater(len(xs), 0)
            # Pixel-exact alignment (within +/- 1 px due to nearest-neighbor discrete rasterization)
            self.assertAlmostEqual(float(xs.min()), float(bx1), delta=1.5)
            self.assertAlmostEqual(float(xs.max() + 1), float(bx2), delta=1.5)
            self.assertAlmostEqual(float(ys.min()), float(by1), delta=1.5)
            self.assertAlmostEqual(float(ys.max() + 1), float(by2), delta=1.5)

    def test_real_voc_dataset_and_dataloaders(self) -> None:
        voc_root = PROJECT_ROOT / "data" / "VOCdevkit" / "VOC2012"
        manifest_path = PROJECT_ROOT / "manifests" / "voc2012_4class_splits.json"
        if not voc_root.exists() or not manifest_path.exists():
            self.skipTest("VOC 2012 dataset or manifest not yet prepared")

        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["train_val_overlap"], 0)
        self.assertGreater(len(manifest["splits"]["train"]), 250)
        self.assertGreater(len(manifest["splits"]["val"]), 250)

        seed_everything(42)
        cfg = load_config(PROJECT_ROOT / "configs" / "base.yaml")
        cfg["data"]["voc_root"] = str(voc_root)
        cfg["data"]["manifest_path"] = str(manifest_path)
        cfg["data"]["num_workers"] = 0
        cfg["data"]["batch_size"] = 4
        cfg["data"]["val_batch_size"] = 4

        train_loader, val_loader = build_dataloaders(cfg)
        batch = next(iter(train_loader))
        self.assertEqual(tuple(batch["images"].shape), (4, 3, 320, 320))
        self.assertEqual(tuple(batch["masks"].shape), (4, 320, 320))
        self.assertEqual(len(batch["boxes"]), 4)
        self.assertEqual(len(batch["labels"]), 4)

        val_batch = next(iter(val_loader))
        self.assertEqual(tuple(val_batch["images"].shape), (4, 3, 320, 320))
        self.assertEqual(tuple(val_batch["masks"].shape), (4, 320, 320))


if __name__ == "__main__":
    unittest.main()
