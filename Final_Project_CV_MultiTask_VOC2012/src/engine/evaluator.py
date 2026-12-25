"""Validation evaluator computing detection mAP@0.5 (with optional Seg-RoI verification), mIoU, and FPS."""

from __future__ import annotations

import time
from typing import Any

import torch

from src.metrics.detection import VOCDetectionEvaluator
from src.metrics.segmentation import SegmentationEvaluator
from src.models.multitask_net import MultiTaskVehicleNet


@torch.no_grad()
def evaluate_model(
    model: MultiTaskVehicleNet,
    val_loader: Any,
    device: torch.device,
    cfg: dict[str, Any],
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    measure_fps: bool = False,
    seg_verify_alpha_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate a single-task or multi-task model on the validation DataLoader."""
    model.eval()
    eval_cfg = cfg["eval"]
    img_size = int(cfg["data"].get("img_size", 320))
    seg_verify_alpha = (
        float(seg_verify_alpha_override)
        if seg_verify_alpha_override is not None
        else float(eval_cfg.get("seg_verify_alpha", 0.0))
    )

    det_eval = VOCDetectionEvaluator(iou_thresh=float(eval_cfg.get("map_iou_thresh", 0.5))) if model.use_det else None
    has_stage2_or_verify = model.use_det and model.use_seg and (seg_verify_alpha > 0.0 or model.roi_refiner is not None)
    det_eval_raw = (
        VOCDetectionEvaluator(iou_thresh=float(eval_cfg.get("map_iou_thresh", 0.5)))
        if has_stage2_or_verify
        else None
    )
    seg_eval = SegmentationEvaluator() if model.use_seg else None

    total_imgs = 0
    total_infer_sec = 0.0

    for batch in val_loader:
        images = batch["images"].to(device, non_blocking=True)
        masks = batch["masks"].to(device, non_blocking=True)

        if measure_fps and device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            outputs = model(images)

        if measure_fps and device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_sec += time.perf_counter() - t0
        total_imgs += images.shape[0]

        if det_eval is not None and "det" in outputs:
            assert model.det_head is not None
            seg_l = outputs.get("seg") if seg_verify_alpha > 0.0 else None
            preds = model.det_head.decode(
                outputs["det"],
                img_size=img_size,
                score_thresh=float(eval_cfg.get("score_thresh", 0.05)),
                nms_iou_thresh=float(eval_cfg.get("nms_iou_thresh", 0.5)),
                max_dets_per_img=int(eval_cfg.get("max_dets_per_img", 100)),
                seg_logits=seg_l,
                seg_verify_alpha=seg_verify_alpha,
            )
            if model.roi_refiner is not None and "p2_feat" in outputs and "seg" in outputs:
                preds = model.roi_refiner.refine_predictions(
                    p2_feat=outputs["p2_feat"],
                    seg_logits=outputs["seg"],
                    stage1_preds=preds,
                    img_size=img_size,
                    nms_iou_thresh=float(eval_cfg.get("roi_nms_iou_thresh", 0.55)),
                    max_dets_per_img=int(eval_cfg.get("max_dets_per_img", 100)),
                    ref_score_weight=float(eval_cfg.get("roi_score_weight", 0.30)),
                )
            det_eval.update(
                batch["image_ids"],
                preds,
                batch["boxes"],
                batch["labels"],
                batch["difficult"],
            )
            if det_eval_raw is not None:
                preds_raw = model.det_head.decode(
                    outputs["det"],
                    img_size=img_size,
                    score_thresh=float(eval_cfg.get("score_thresh", 0.05)),
                    nms_iou_thresh=float(eval_cfg.get("nms_iou_thresh", 0.5)),
                    max_dets_per_img=int(eval_cfg.get("max_dets_per_img", 100)),
                    seg_logits=None,
                    seg_verify_alpha=0.0,
                )
                det_eval_raw.update(
                    batch["image_ids"],
                    preds_raw,
                    batch["boxes"],
                    batch["labels"],
                    batch["difficult"],
                )

        if seg_eval is not None and "seg" in outputs:
            seg_eval.update(outputs["seg"], masks)

    metrics: dict[str, Any] = {}
    if det_eval is not None:
        metrics["det"] = det_eval.compute()
    if det_eval_raw is not None:
        metrics["det_raw"] = det_eval_raw.compute()
    if seg_eval is not None:
        metrics["seg"] = seg_eval.compute()

    if measure_fps and total_infer_sec > 0:
        metrics["speed"] = {
            "num_images": total_imgs,
            "total_sec": round(total_infer_sec, 4),
            "fps": round(total_imgs / total_infer_sec, 2),
            "ms_per_img": round((total_infer_sec / max(total_imgs, 1)) * 1000.0, 2),
        }

    return metrics
