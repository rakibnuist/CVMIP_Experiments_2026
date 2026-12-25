"""End-to-end unit tests for models, losses, DB-MTL, PCGrad, and VOC 2012 metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.losses.det_loss import FCOSLoss
from src.losses.mtl_balancer import MultiTaskGradientManager
from src.losses.seg_loss import SegmentationLoss
from src.metrics.detection import VOCDetectionEvaluator
from src.metrics.segmentation import SegmentationEvaluator
from src.models.multitask_net import build_model_from_config
from src.utils.config import load_config


class TestModelsLossesMetrics(unittest.TestCase):
    def _dummy_batch(self, batch_size: int = 2) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        images = torch.randn(batch_size, 3, 320, 320)
        masks = torch.randint(0, 5, (batch_size, 320, 320), dtype=torch.int64)
        masks[:, :10, :10] = 255  # include void border
        boxes = [
            torch.tensor([[20.0, 30.0, 140.0, 180.0], [200.0, 210.0, 212.0, 222.0]], dtype=torch.float32),
            torch.tensor([[50.0, 60.0, 290.0, 250.0]], dtype=torch.float32),
        ][:batch_size]
        labels = [
            torch.tensor([0, 2], dtype=torch.int64),
            torch.tensor([3], dtype=torch.int64),
        ][:batch_size]
        return images, masks, boxes, labels

    def test_all_four_model_configs_forward_and_backward(self) -> None:
        images, masks, boxes, labels = self._dummy_batch(batch_size=2)
        seg_loss_fn = SegmentationLoss(use_box_aware_seg=True)

        for cfg_name in (
            "det_only.yaml",
            "seg_only.yaml",
            "joint_baseline.yaml",
            "ablation_aligned_dbmtl.yaml",
            "ablation_arch.yaml",
            "joint_improved_v3.yaml",
            "joint_improved_v4.yaml",
            "dualbridge_mtl.yaml",
        ):
            cfg = load_config(PROJECT_ROOT / "configs" / cfg_name)
            cfg["model"]["pretrained"] = False  # fast offline unit test
            model = build_model_from_config(cfg)
            det_loss_fn = FCOSLoss(
                strides=tuple(cfg["model"]["det_strides"]),
                use_qfl=bool(cfg["model"].get("use_qfl", True)),
            )
            seg_loss_fn = SegmentationLoss(
                lovasz_weight=float(cfg["loss"].get("seg_lovasz_weight", 0.0)),
                box_proj_weight=float(cfg["loss"].get("seg_box_proj_weight", 0.0)),
                use_box_aware_seg=bool(cfg["loss"].get("use_box_aware_seg", False)),
            )
            out = model(images)

            if model.use_det:
                self.assertIn("det", out)
                d_loss = det_loss_fn(out["det"], boxes, labels)
                self.assertTrue(torch.isfinite(d_loss["loss_det"]))
                self.assertGreater(float(d_loss["num_pos"]), 0.0)
                preds = model.det_head.decode(
                    out["det"],
                    img_size=320,
                    score_thresh=0.001,
                    seg_logits=out.get("seg"),
                    seg_verify_alpha=float(cfg["eval"].get("seg_verify_alpha", 0.0)),
                )
                if model.roi_refiner is not None:
                    roi_l = model.roi_refiner.compute_training_loss(
                        out["p2_feat"], out["seg"], preds, boxes, labels, img_size=320
                    )
                    self.assertTrue(torch.isfinite(roi_l))
                    roi_l.backward()
                    preds = model.roi_refiner.refine_predictions(out["p2_feat"], out["seg"], preds, img_size=320)
                self.assertEqual(len(preds), 2)

            if model.use_seg:
                self.assertIn("seg", out)
                self.assertEqual(tuple(out["seg"].shape), (2, 5, 320, 320))
                s_loss = seg_loss_fn(out["seg"], masks, boxes_list=boxes, labels_list=labels)
                self.assertTrue(torch.isfinite(s_loss["loss_seg"]))

            if cfg["task_mode"] == "joint":
                mgr = MultiTaskGradientManager(
                    use_db_mtl=cfg["loss"]["use_db_mtl"],
                    use_aligned_mtl=bool(cfg["loss"].get("use_aligned_mtl", False)),
                    stage_wise_balance=bool(cfg["loss"].get("stage_wise_balance", False)),
                    use_pcgrad=cfg["loss"]["use_pcgrad"],
                )
                telem = mgr.compute_diagnostics_and_backward(
                    model, d_loss["loss_det"], s_loss["loss_seg"], measure_telemetry=True
                )
                for stage in ("C2", "C3", "C4", "C5", "overall"):
                    self.assertIn(stage, telem)
                    self.assertTrue(-1.01 <= telem[stage]["cos"] <= 1.01)
                # Ensure encoder and heads received non-NaN gradients
                for p in model.parameters():
                    if p.grad is not None:
                        self.assertTrue(torch.isfinite(p.grad).all())

    def test_voc_detection_metric_exact(self) -> None:
        ev = VOCDetectionEvaluator()
        # 2 images: img1 has 1 non-diff car + 1 diff car; img2 has 1 bus
        ev.update(
            image_ids=["img1", "img2"],
            preds=[
                {
                    "boxes": np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32),
                    "scores": np.array([0.9, 0.8], dtype=np.float32),
                    "labels": np.array([0, 0], dtype=np.int64),
                },
                {
                    "boxes": np.array([[20, 20, 80, 80]], dtype=np.float32),
                    "scores": np.array([0.95], dtype=np.float32),
                    "labels": np.array([1], dtype=np.int64),
                },
            ],
            gt_boxes_list=[
                np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32),
                np.array([[20, 20, 80, 80]], dtype=np.float32),
            ],
            gt_labels_list=[
                np.array([0, 0], dtype=np.int64),
                np.array([1], dtype=np.int64),
            ],
            gt_difficult_list=[
                np.array([0, 1], dtype=np.int64),  # second car box is difficult -> ignored
                np.array([0], dtype=np.int64),
            ],
        )
        res = ev.compute()
        self.assertAlmostEqual(res["per_class_ap50"]["car"], 1.0, places=5)
        self.assertAlmostEqual(res["per_class_ap50"]["bus"], 1.0, places=5)
        self.assertAlmostEqual(res["per_class_ap50"]["motorbike"], 0.0, places=5)
        self.assertAlmostEqual(res["mAP50"], 0.5, places=5)

    def test_segmentation_metric_ignores_void(self) -> None:
        ev = SegmentationEvaluator()
        gt = torch.tensor([[[0, 1, 255], [2, 3, 4]]], dtype=torch.int64)
        logits = torch.zeros((1, 5, 2, 3), dtype=torch.float32)
        # Predict every non-void pixel perfectly, and arbitrary class on void pixel
        logits[0, 0, 0, 0] = 5.0
        logits[0, 1, 0, 1] = 5.0
        logits[0, 4, 0, 2] = 5.0  # void pixel -> must be ignored
        logits[0, 2, 1, 0] = 5.0
        logits[0, 3, 1, 1] = 5.0
        logits[0, 4, 1, 2] = 5.0
        ev.update(logits, gt)
        res = ev.compute()
        self.assertAlmostEqual(res["mIoU_fg4"], 1.0, places=5)
        self.assertAlmostEqual(res["mIoU_all5"], 1.0, places=5)
        self.assertAlmostEqual(res["pixel_acc"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
