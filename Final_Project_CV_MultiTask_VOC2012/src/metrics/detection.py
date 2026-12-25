"""Official PASCAL VOC 2012 all-point interpolated mAP@0.5 evaluation metric."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from src.data.constants import DET_CLASSES


def compute_voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute PASCAL VOC 2010-2012 exact all-point interpolated Average Precision."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def _box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between a single box [4] and an array of boxes [M, 4]."""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])

    iw = np.maximum(ix2 - ix1, 0.0)
    ih = np.maximum(iy2 - iy1, 0.0)
    inter = iw * ih

    area1 = max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)
    area2 = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    union = np.maximum(area1 + area2 - inter, 1e-12)
    return inter / union


class VOCDetectionEvaluator:
    """Accumulates predictions & GT boxes across validation batches and computes VOC mAP@0.5."""

    def __init__(self, class_names: tuple[str, ...] = DET_CLASSES, iou_thresh: float = 0.5) -> None:
        self.class_names = class_names
        self.iou_thresh = float(iou_thresh)
        self.reset()

    def reset(self) -> None:
        # ground_truths[cls_id][image_id] = {"boxes": ndarray[M, 4], "difficult": ndarray[M]}
        self.ground_truths: dict[int, dict[str, dict[str, np.ndarray]]] = {
            c: {} for c in range(len(self.class_names))
        }
        # predictions[cls_id] = list of (image_id, score, box[4])
        self.predictions: dict[int, list[tuple[str, float, np.ndarray]]] = {
            c: [] for c in range(len(self.class_names))
        }

    def update(
        self,
        image_ids: list[str],
        preds: list[dict[str, Any]],
        gt_boxes_list: list[Any],
        gt_labels_list: list[Any],
        gt_difficult_list: list[Any],
    ) -> None:
        for img_id, pred, gt_b, gt_l, gt_d in zip(
            image_ids, preds, gt_boxes_list, gt_labels_list, gt_difficult_list
        ):
            gb = gt_b.detach().cpu().numpy() if hasattr(gt_b, "detach") else np.asarray(gt_b, dtype=np.float32)
            gl = gt_l.detach().cpu().numpy() if hasattr(gt_l, "detach") else np.asarray(gt_l, dtype=np.int64)
            gd = gt_d.detach().cpu().numpy() if hasattr(gt_d, "detach") else np.asarray(gt_d, dtype=np.int64)

            for c in range(len(self.class_names)):
                mask = gl == c
                if np.any(mask):
                    self.ground_truths[c][img_id] = {
                        "boxes": gb[mask].reshape(-1, 4).astype(np.float32),
                        "difficult": gd[mask].astype(bool),
                    }

            pb = pred["boxes"].detach().float().cpu().numpy() if hasattr(pred["boxes"], "detach") else np.asarray(pred["boxes"], dtype=np.float32)
            ps = pred["scores"].detach().float().cpu().numpy() if hasattr(pred["scores"], "detach") else np.asarray(pred["scores"], dtype=np.float32)
            pl = pred["labels"].detach().cpu().numpy() if hasattr(pred["labels"], "detach") else np.asarray(pred["labels"], dtype=np.int64)

            for box, score, lbl in zip(pb, ps, pl):
                c = int(lbl)
                if 0 <= c < len(self.class_names):
                    self.predictions[c].append((img_id, float(score), box.astype(np.float32)))

    def compute(self) -> dict[str, Any]:
        per_class_ap: dict[str, float] = {}
        per_class_stats: dict[str, dict[str, float]] = {}

        for c, cls_name in enumerate(self.class_names):
            gt_by_img = self.ground_truths[c]
            npos = sum(int(np.sum(~entry["difficult"])) for entry in gt_by_img.values())
            matched = {img_id: np.zeros(len(entry["boxes"]), dtype=bool) for img_id, entry in gt_by_img.items()}

            preds_c = self.predictions[c]
            if npos == 0 or len(preds_c) == 0:
                per_class_ap[cls_name] = 0.0
                per_class_stats[cls_name] = {"ap50": 0.0, "npos": float(npos), "ndets": float(len(preds_c))}
                continue

            # Sort predictions by descending confidence score
            preds_c.sort(key=lambda item: item[1], reverse=True)
            tp = np.zeros(len(preds_c), dtype=np.float64)
            fp = np.zeros(len(preds_c), dtype=np.float64)

            for i, (img_id, _score, box) in enumerate(preds_c):
                entry = gt_by_img.get(img_id)
                if entry is None:
                    fp[i] = 1.0
                    continue

                ious = _box_iou_one_to_many(box, entry["boxes"])
                best_j = int(np.argmax(ious))
                best_iou = float(ious[best_j])

                if best_iou >= self.iou_thresh:
                    if not entry["difficult"][best_j]:
                        if not matched[img_id][best_j]:
                            tp[i] = 1.0
                            matched[img_id][best_j] = True
                        else:
                            fp[i] = 1.0
                    # Matching a difficult GT box is ignored per official VOC protocol
                else:
                    fp[i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / float(npos)
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            ap = compute_voc_ap(rec, prec)

            per_class_ap[cls_name] = ap
            per_class_stats[cls_name] = {
                "ap50": ap,
                "npos": float(npos),
                "ndets": float(len(preds_c)),
                "max_recall": float(rec[-1]) if len(rec) > 0 else 0.0,
            }

        map50 = float(np.mean(list(per_class_ap.values())))
        return {
            "mAP50": map50,
            "per_class_ap50": per_class_ap,
            "per_class_stats": per_class_stats,
        }
