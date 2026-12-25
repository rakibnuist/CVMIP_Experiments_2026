"""Deterministic training engine with Model EMA, warmup+cosine LR, AMP (BF16/FP16), and gradient telemetry."""

from __future__ import annotations

import copy
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.constants import IGNORE_INDEX
from src.data.dataset import build_dataloaders
from src.engine.evaluator import evaluate_model
from src.losses.det_loss import FCOSLoss
from src.losses.mtl_balancer import MultiTaskGradientManager
from src.losses.seg_loss import SegmentationLoss
from src.models.multitask_net import MultiTaskVehicleNet, build_model_from_config
from src.utils.seed import seed_everything


class ModelEMA:
    """Exponential Moving Average of model weights & BN buffers for low-variance generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.985) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # Smooth warmup ramp so early epochs aren't anchored to random head init
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def _select_amp_dtype(device: torch.device, enabled: bool) -> tuple[bool, torch.dtype]:
    if not enabled or device.type != "cuda":
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _aggregate_telemetry(step_records: list[dict[str, Any]]) -> dict[str, Any]:
    if not step_records:
        return {}
    agg: dict[str, Any] = {}
    stages = [k for k in step_records[0].keys() if k != "effective_weights"]
    for st in stages:
        metrics_keys = list(step_records[0][st].keys())
        agg[st] = {
            mk: round(sum(float(rec[st][mk]) for rec in step_records) / len(step_records), 6)
            for mk in metrics_keys
        }
    if "effective_weights" in step_records[0]:
        ew_recs = [r["effective_weights"] for r in step_records if "effective_weights" in r]
        if ew_recs:
            agg["effective_weights"] = {
                "scale_det": round(sum(r["scale_det"] for r in ew_recs) / len(ew_recs), 6),
                "scale_seg": round(sum(r["scale_seg"] for r in ew_recs) / len(ew_recs), 6),
                "pcgrad_rate": round(sum(1.0 if r["pcgrad_triggered"] else 0.0 for r in ew_recs) / len(ew_recs), 6),
            }
    return agg


def _compute_selection_score(task_mode: str, val_metrics: dict[str, Any]) -> float:
    if task_mode == "det_only":
        return float(val_metrics["det"]["mAP50"])
    if task_mode == "seg_only":
        return float(val_metrics["seg"]["mIoU_fg4"])
    return 0.5 * (float(val_metrics["det"]["mAP50"]) + float(val_metrics["seg"]["mIoU_fg4"]))


def train_experiment(
    cfg: dict[str, Any],
    project_root: Path,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a full training & evaluation experiment and save best checkpoint, logs, and summary JSON."""
    exp_name = cfg["experiment_name"]
    task_mode = cfg["task_mode"]
    seed = int(cfg.get("seed", 42))
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", True)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = _select_amp_dtype(device, bool(cfg["train"].get("amp", True)))
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    cfg_resolved = dict(cfg)
    cfg_resolved["data"] = dict(cfg["data"])
    for key in ("voc_root", "manifest_path"):
        p = Path(cfg_resolved["data"][key])
        if not p.is_absolute():
            cfg_resolved["data"][key] = str((project_root / p).resolve())

    train_loader, val_loader = build_dataloaders(cfg_resolved)
    model: MultiTaskVehicleNet = build_model_from_config(cfg_resolved).to(device)
    param_counts = model.count_parameters()

    ema_decay = float(cfg["train"].get("ema_decay", 0.985))
    model_ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    loss_cfg = cfg["loss"]
    det_criterion = (
        FCOSLoss(
            num_classes=int(cfg["model"].get("num_det_classes", 4)),
            strides=tuple(cfg["model"].get("det_strides", [4, 8, 16, 32])),
            cls_weight=float(loss_cfg.get("det_cls_weight", 1.0)),
            reg_weight=float(loss_cfg.get("det_reg_weight", 1.5)),
            ctr_weight=float(loss_cfg.get("det_ctr_weight", 0.5)),
            use_qfl=bool(cfg["model"].get("use_qfl", True)),
        )
        if model.use_det
        else None
    )
    seg_criterion = (
        SegmentationLoss(
            num_classes=int(cfg["model"].get("num_seg_classes", 5)),
            ce_weight=float(loss_cfg.get("seg_ce_weight", 1.0)),
            dice_weight=float(loss_cfg.get("seg_dice_weight", 1.0)),
            lovasz_weight=float(loss_cfg.get("seg_lovasz_weight", 0.0)),
            box_proj_weight=float(loss_cfg.get("seg_box_proj_weight", 0.0)),
            use_box_aware_seg=bool(loss_cfg.get("use_box_aware_seg", False)),
            box_seg_beta=float(loss_cfg.get("box_seg_beta", 0.5)),
        )
        if model.use_seg
        else None
    )
    seg_aux_weight = float(loss_cfg.get("seg_aux_weight", 0.25))
    roi_refiner_weight = float(loss_cfg.get("roi_refiner_weight", 1.0))

    grad_manager = MultiTaskGradientManager(
        use_db_mtl=bool(loss_cfg.get("use_db_mtl", False)),
        db_mtl_beta=float(loss_cfg.get("db_mtl_beta", 0.9)),
        db_mtl_tau=float(loss_cfg.get("db_mtl_tau", 0.15)),
        db_mtl_max_ratio=float(loss_cfg.get("db_mtl_max_ratio", 3.0)),
        use_aligned_mtl=bool(loss_cfg.get("use_aligned_mtl", False)),
        stage_wise_balance=bool(loss_cfg.get("stage_wise_balance", False)),
        use_pcgrad=bool(loss_cfg.get("use_pcgrad", False)),
        det_weight=float(loss_cfg.get("det_weight", 1.0)),
        seg_weight=float(loss_cfg.get("seg_weight", 1.0)),
    )

    train_cfg = cfg["train"]
    epochs = int(train_cfg.get("epochs", 100))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 4))
    lr = float(train_cfg.get("lr", 3e-4))
    backbone_lr_mult = float(train_cfg.get("backbone_lr_mult", 0.2))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 5.0))
    eval_interval = int(train_cfg.get("eval_interval", 2))
    log_grad_conflict = bool(train_cfg.get("log_grad_conflict", False)) and (task_mode == "joint")
    grad_log_every = int(train_cfg.get("grad_log_every_n_steps", 7))

    optimizer = torch.optim.AdamW(
        model.optimizer_param_groups(lr=lr, backbone_lr_mult=backbone_lr_mult, weight_decay=weight_decay)
    )

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch_idx - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    ckpt_dir = project_root / "outputs" / "checkpoints"
    log_dir = project_root / "outputs" / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = ckpt_dir / f"{exp_name}_best.pt"
    log_path = log_dir / f"{exp_name}_history.json"

    if verbose:
        print(
            f"\n{'=' * 78}\n"
            f"Starting Experiment: {exp_name} | mode={task_mode} | seed={seed} | "
            f"device={device} | amp={amp_dtype if use_amp else 'fp32'} | ema={ema_decay}\n"
            f"Params: {param_counts}\n"
            f"Train batches/epoch: {len(train_loader)} | Val images: {len(val_loader.dataset)} | Epochs: {epochs}\n"
            f"{'=' * 78}"
        )

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sums: dict[str, float] = defaultdict(float)
        telemetry_records: list[dict[str, Any]] = []
        num_steps = 0

        for step_idx, batch in enumerate(train_loader):
            images = batch["images"].to(device, non_blocking=True)
            masks = batch["masks"].to(device, non_blocking=True)
            boxes = batch["boxes"]
            labels = batch["labels"]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(images)

            det_loss_dict = (
                det_criterion(outputs["det"], boxes, labels)
                if det_criterion is not None
                else None
            )
            seg_loss_dict = (
                seg_criterion(
                    outputs["seg"],
                    masks,
                    boxes_list=boxes,
                    labels_list=labels,
                    difficult_list=batch["difficult"],
                )
                if seg_criterion is not None
                else None
            )
            if seg_loss_dict is not None and "seg_aux" in outputs and seg_aux_weight > 0.0:
                aux_ce = F.cross_entropy(outputs["seg_aux"].float(), masks, ignore_index=IGNORE_INDEX)
                # seg_aux uses detached seg_feat, so backward() trains only the 1x1 probe cleanly
                # without inflating loss_seg or distorting seg_decoder / DB-MTL scaling
                (seg_aux_weight * aux_ce).backward()
                seg_loss_dict["loss_seg_aux"] = aux_ce.detach()

            if model.roi_refiner is not None and "p2_feat" in outputs and "seg" in outputs:
                assert model.det_head is not None
                stage1_props = model.det_head.decode(
                    outputs["det"],
                    img_size=images.shape[-1],
                    score_thresh=0.05,
                    nms_iou_thresh=0.6,
                    max_dets_per_img=24,
                )
                roi_loss = model.roi_refiner.compute_training_loss(
                    p2_feat=outputs["p2_feat"],
                    seg_logits=outputs["seg"],
                    stage1_preds=stage1_props,
                    gt_boxes_list=boxes,
                    gt_labels_list=labels,
                    img_size=images.shape[-1],
                )
                # MaskGuidedRoIRefiner detaches p2_feat & seg_logits, so backward() trains Stage-2 cleanly
                (roi_refiner_weight * roi_loss).backward()
                loss_sums["loss_roi_refiner"] += float(roi_loss.detach().item())

            if task_mode == "det_only":
                assert det_loss_dict is not None
                total_loss = det_loss_dict["loss_det"]
                if use_scaler:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                for k, v in det_loss_dict.items():
                    loss_sums[k] += float(v.detach().item())
            elif task_mode == "seg_only":
                assert seg_loss_dict is not None
                total_loss = seg_loss_dict["loss_seg"]
                if use_scaler:
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                for k, v in seg_loss_dict.items():
                    loss_sums[k] += float(v.detach().item())
            else:
                assert det_loss_dict is not None and seg_loss_dict is not None
                measure_now = log_grad_conflict and (step_idx % grad_log_every == 0)
                telem = grad_manager.compute_diagnostics_and_backward(
                    model=model,
                    loss_det=det_loss_dict["loss_det"],
                    loss_seg=seg_loss_dict["loss_seg"],
                    measure_telemetry=measure_now,
                )
                if telem:
                    telemetry_records.append(telem)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
                for k, v in det_loss_dict.items():
                    loss_sums[k] += float(v.detach().item())
                for k, v in seg_loss_dict.items():
                    loss_sums[k] += float(v.detach().item())
                loss_sums["loss_total"] += float(
                    det_loss_dict["loss_det"].detach().item() + seg_loss_dict["loss_seg"].detach().item()
                )

            if model_ema is not None:
                model_ema.update(model)

            num_steps += 1

        scheduler.step()
        ep_time = time.perf_counter() - ep_t0

        avg_losses = {k: round(v / max(num_steps, 1), 5) for k, v in loss_sums.items()}
        agg_telem = _aggregate_telemetry(telemetry_records)

        record: dict[str, Any] = {
            "epoch": epoch,
            "lr_head": round(optimizer.param_groups[1]["lr"], 7),
            "lr_backbone": round(optimizer.param_groups[0]["lr"], 7),
            "epoch_sec": round(ep_time, 2),
            "train_losses": avg_losses,
        }
        if agg_telem:
            record["grad_telemetry"] = agg_telem

        # Evaluate every 4 epochs early (1..40), then every `eval_interval` epochs (41..epochs)
        step_eval = (eval_interval * 2) if epoch <= 40 else eval_interval
        do_eval = (epoch % step_eval == 0) or (epoch == epochs) or (epoch == 1) or (epoch == 2)
        if do_eval:
            eval_net = model_ema.ema if model_ema is not None else model
            val_metrics = evaluate_model(
                eval_net, val_loader, device, cfg_resolved, use_amp=use_amp, amp_dtype=amp_dtype
            )
            score = _compute_selection_score(task_mode, val_metrics)
            val_snap: dict[str, Any] = {"selection_score": round(score, 5)}
            if "det" in val_metrics:
                val_snap["mAP50"] = round(val_metrics["det"]["mAP50"], 5)
                val_snap["per_class_ap50"] = {
                    k: round(v, 5) for k, v in val_metrics["det"]["per_class_ap50"].items()
                }
            if "det_raw" in val_metrics:
                val_snap["mAP50_raw"] = round(val_metrics["det_raw"]["mAP50"], 5)
            if "seg" in val_metrics:
                val_snap["mIoU_fg4"] = round(val_metrics["seg"]["mIoU_fg4"], 5)
                val_snap["mIoU_all5"] = round(val_metrics["seg"]["mIoU_all5"], 5)
                val_snap["per_class_iou"] = {
                    k: round(v, 5) for k, v in val_metrics["seg"]["per_class_iou"].items()
                }
            record["val"] = val_snap

            is_best = score > best_score
            if is_best:
                best_score = score
                best_epoch = epoch
                torch.save(
                    {
                        "experiment_name": exp_name,
                        "epoch": epoch,
                        "best_score": best_score,
                        "config": cfg,
                        "param_counts": param_counts,
                        "model_state_dict": eval_net.state_dict(),
                        "val_metrics": val_metrics,
                    },
                    best_ckpt_path,
                )

            if verbose and (epoch in (1, 2) or epoch % 10 == 0 or epoch == epochs or is_best):
                parts = [f"Ep {epoch:03d}/{epochs} ({ep_time:.1f}s)"]
                if "loss_det" in avg_losses:
                    parts.append(f"Ldet={avg_losses['loss_det']:.3f}")
                if "loss_seg" in avg_losses:
                    parts.append(f"Lseg={avg_losses['loss_seg']:.3f}")
                if "mAP50" in val_snap:
                    if "mAP50_raw" in val_snap:
                        parts.append(f"mAP@50={val_snap['mAP50']*100:.2f}% (raw={val_snap['mAP50_raw']*100:.2f}%)")
                    else:
                        parts.append(f"mAP@50={val_snap['mAP50']*100:.2f}%")
                if "mIoU_fg4" in val_snap:
                    parts.append(f"mIoU4={val_snap['mIoU_fg4']*100:.2f}% (5c={val_snap['mIoU_all5']*100:.2f}%)")
                if agg_telem and "overall" in agg_telem:
                    ov = agg_telem["overall"]
                    parts.append(
                        f"cos={ov['cos']:+.3f} conf={ov['conflict']*100:.0f}% nr={ov['norm_ratio_raw']:.2f}"
                    )
                if is_best:
                    parts.append("[BEST]")
                print(" | ".join(parts), flush=True)

        history.append(record)

    total_train_sec = time.perf_counter() - t_start

    # Reload best checkpoint and benchmark cleanly
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    final_eval = evaluate_model(
        model, val_loader, device, cfg_resolved, use_amp=use_amp, amp_dtype=amp_dtype, measure_fps=True
    )

    summary = {
        "experiment_name": exp_name,
        "task_mode": task_mode,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_selection_score": round(best_score, 5),
        "total_train_sec": round(total_train_sec, 2),
        "param_counts": param_counts,
        "config": cfg,
        "best_val_metrics": final_eval,
        "history": history,
    }
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(f"\n>>> Finished {exp_name} in {total_train_sec:.1f}s | Best Epoch: {best_epoch}")
        if "det" in final_eval:
            d = final_eval["det"]
            raw_str = f" (raw={final_eval['det_raw']['mAP50']*100:.2f}%)" if "det_raw" in final_eval else ""
            print(
                f"    Detection  mAP@0.5  : {d['mAP50']*100:.2f}%{raw_str} | "
                f"Per-class: { {k: round(v*100, 2) for k, v in d['per_class_ap50'].items()} }"
            )
        if "seg" in final_eval:
            s = final_eval["seg"]
            print(
                f"    Seg        mIoU_fg4 : {s['mIoU_fg4']*100:.2f}% | mIoU_all5: {s['mIoU_all5']*100:.2f}% | "
                f"Per-class: { {k: round(v*100, 2) for k, v in s['per_class_iou'].items()} }"
            )
        if "speed" in final_eval:
            print(f"    Val Speed           : {final_eval['speed']['fps']:.1f} FPS ({final_eval['speed']['ms_per_img']:.2f} ms/img)")
        print(f"    Saved checkpoint    : {best_ckpt_path}")
        print(f"    Saved full history  : {log_path}\n")

    return summary
