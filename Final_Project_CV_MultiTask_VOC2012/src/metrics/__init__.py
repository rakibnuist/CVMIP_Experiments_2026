"""Evaluation metrics for object detection (VOC mAP@0.5) and semantic segmentation (mIoU)."""

from src.metrics.detection import VOCDetectionEvaluator, compute_voc_ap
from src.metrics.segmentation import SegmentationEvaluator

__all__ = [
    "SegmentationEvaluator",
    "VOCDetectionEvaluator",
    "compute_voc_ap",
]
