"""DB-MTL Dual-Balancing (Lin et al., Neural Networks 2025), Aligned-MTL (Senushkin et al., CVPR 2023),
optional PCGrad, and stage-wise C2..C5 gradient telemetry.

Optimized 2-pass zero-sync implementation:
- Eliminates redundant 3rd backward pass by saving raw shared-trunk gradients after Pass 1
  (which already populates detection branch gradients), clearing only shared-trunk .grad,
  and running Pass 2 (which populates segmentation branch gradients and frees the graph).
- Supports exact closed-form 2x2 Aligned-MTL eigendecomposition globally or per encoder stage
  (stem, C2, C3, C4, C5) with O(1) extra compute to equalize Gram condition numbers and resolve
  directional conflicts while capping late-epoch amplification.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _aligned_mtl_2x2_weights(a: float, b: float, dot: float, eps: float = 1e-8) -> tuple[float, float]:
    """Closed-form Aligned-MTL (CVPR 2023, Alg. 1) weights for K=2 task gradients with norms (a, b) and dot."""
    if a <= eps and b <= eps:
        return 1.0, 1.0
    if a <= eps:
        return 0.0, 1.0
    if b <= eps:
        return 1.0, 0.0

    g11 = a * a
    g22 = b * b
    g12 = max(min(dot, a * b), -a * b)

    # Exact symmetric 2x2 eigendecomposition: G = V diag(lam1, lam2) V^T
    tr = g11 + g22
    diff = g11 - g22
    disc = math.sqrt(max(diff * diff + 4.0 * g12 * g12, 0.0))
    lam1 = max(0.5 * (tr + disc), eps)
    lam2 = max(0.5 * (tr - disc), eps)

    if abs(g12) <= 1e-12:
        if g11 >= g22:
            v1x, v1y = 1.0, 0.0
            v2x, v2y = 0.0, 1.0
        else:
            v1x, v1y = 0.0, 1.0
            v2x, v2y = 1.0, 0.0
    else:
        # Eigenvector for lam1: (g11 - lam1)*x + g12*y = 0 -> (g12, lam1 - g11)
        vx = g12
        vy = lam1 - g11
        vn = math.hypot(vx, vy)
        v1x, v1y = vx / max(vn, 1e-12), vy / max(vn, 1e-12)
        v2x, v2y = -v1y, v1x

    # B = sqrt(lam2) * V diag(1/sqrt(lam1), 1/sqrt(lam2)) V^T, alpha = B @ [1, 1]^T
    s1 = math.sqrt(lam2 / lam1)
    s2 = 1.0
    p1 = v1x + v1y
    p2 = v2x + v2y
    w1 = s1 * v1x * p1 + s2 * v2x * p2
    w2 = s1 * v1y * p1 + s2 * v2y * p2
    return max(w1, eps), max(w2, eps)


def _flat_norm_and_dot(
    grads_a: list[torch.Tensor | None],
    grads_b: list[torch.Tensor | None],
    device: torch.device,
) -> tuple[float, float, float]:
    """Compute (||a||_2, ||b||_2, a . b) using GPU-side accumulation with a single host sync."""
    norm_a_sq = torch.zeros((), device=device, dtype=torch.float32)
    norm_b_sq = torch.zeros((), device=device, dtype=torch.float32)
    dot_ab = torch.zeros((), device=device, dtype=torch.float32)

    for ga, gb in zip(grads_a, grads_b):
        if ga is not None:
            ga_f = ga.float().reshape(-1)
            norm_a_sq = norm_a_sq + torch.dot(ga_f, ga_f)
        if gb is not None:
            gb_f = gb.float().reshape(-1)
            norm_b_sq = norm_b_sq + torch.dot(gb_f, gb_f)
        if ga is not None and gb is not None:
            dot_ab = dot_ab + torch.dot(ga.float().reshape(-1), gb.float().reshape(-1))

    vals = torch.stack([norm_a_sq, norm_b_sq, dot_ab]).cpu().tolist()
    return math.sqrt(max(vals[0], 0.0)), math.sqrt(max(vals[1], 0.0)), float(vals[2])


class MultiTaskGradientManager:
    """Handles stage-wise C2..C5 gradient conflict diagnostics, DB-MTL, Aligned-MTL, and optional PCGrad."""

    def __init__(
        self,
        use_db_mtl: bool = False,
        db_mtl_beta: float = 0.9,
        db_mtl_tau: float = 0.15,
        db_mtl_max_ratio: float = 3.0,
        use_aligned_mtl: bool = False,
        stage_wise_balance: bool = False,
        use_pcgrad: bool = False,
        det_weight: float = 1.0,
        seg_weight: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        self.use_db_mtl = bool(use_db_mtl)
        self.db_mtl_beta = float(db_mtl_beta)
        self.db_mtl_tau = float(db_mtl_tau)
        self.db_mtl_max_ratio = float(db_mtl_max_ratio)
        self.use_aligned_mtl = bool(use_aligned_mtl)
        self.stage_wise_balance = bool(stage_wise_balance)
        self.use_pcgrad = bool(use_pcgrad)
        self.det_weight = float(det_weight)
        self.seg_weight = float(seg_weight)
        self.eps = float(eps)

        self.ema_norm_det: float | None = None
        self.ema_norm_seg: float | None = None
        self.stage_ema_det: dict[str, float] = {}
        self.stage_ema_seg: dict[str, float] = {}

    def compute_diagnostics_and_backward(
        self,
        model: nn.Module,
        loss_det: torch.Tensor,
        loss_seg: torch.Tensor,
        measure_telemetry: bool = True,
    ) -> dict[str, Any]:
        """Run exact 2-pass backward for DB-MTL / Aligned-MTL / PCGrad / telemetry, or 1-pass for baseline."""
        need_separate = self.use_db_mtl or self.use_aligned_mtl or self.use_pcgrad or measure_telemetry

        if not need_separate:
            total_loss = self.det_weight * loss_det + self.seg_weight * loss_seg
            total_loss.backward()
            return {}

        shared_params: list[nn.Parameter] = model.shared_parameters()
        device = shared_params[0].device

        # Pass 1: detection loss populates det head/fpn/bridge .grad AND shared_params .grad
        (self.det_weight * loss_det).backward(retain_graph=True)
        g_det_raw: list[torch.Tensor | None] = [
            p.grad.detach().clone() if p.grad is not None else None for p in shared_params
        ]
        # Clear ONLY shared_params .grad so Pass 2 yields pure seg gradients on the shared trunk
        for p in shared_params:
            p.grad = None

        # Pass 2: segmentation loss populates seg head/decoder/bridge .grad AND shared_params .grad
        (self.seg_weight * loss_seg).backward()
        g_seg_raw: list[torch.Tensor | None] = [
            p.grad.detach().clone() if p.grad is not None else None for p in shared_params
        ]

        loss_det_val = max(float(loss_det.detach().item()), self.eps)
        loss_seg_val = max(float(loss_seg.detach().item()), self.eps)

        # Stage-wise gradient telemetry (computed on raw task gradients; cos is positive-scale invariant)
        telemetry: dict[str, Any] = {}
        overall_nd_raw, overall_ns_raw, overall_dot_raw = _flat_norm_and_dot(g_det_raw, g_seg_raw, device)

        stage_stats_cache: dict[str, tuple[float, float, float]] = {}
        stage_indices: dict[str, list[int]] = {}
        need_stage_groups = measure_telemetry or self.stage_wise_balance
        if need_stage_groups:
            stage_groups: dict[str, list[nn.Parameter]] = model.encoder_stage_parameters()
            id_to_idx = {id(p): i for i, p in enumerate(shared_params)}
            covered: set[int] = set()
            for stage_name, stage_params in stage_groups.items():
                idxs = [id_to_idx[id(p)] for p in stage_params if id(p) in id_to_idx]
                stage_indices[stage_name] = idxs
                covered.update(idxs)
                s_gd = [g_det_raw[i] for i in idxs]
                s_gs = [g_seg_raw[i] for i in idxs]
                stage_stats_cache[stage_name] = _flat_norm_and_dot(s_gd, s_gs, device)
            rem = [i for i in range(len(shared_params)) if i not in covered]
            if rem:
                stage_indices["stem"] = rem
                stage_stats_cache["stem"] = _flat_norm_and_dot(
                    [g_det_raw[i] for i in rem], [g_seg_raw[i] for i in rem], device
                )

        if measure_telemetry:
            overall_cos = overall_dot_raw / max(overall_nd_raw * overall_ns_raw, 1e-12)
            # Log-transformed DB-MTL objective norm ratio for direct comparison
            obj_ratio = (overall_nd_raw / max(self.det_weight * loss_det_val, self.eps)) / max(
                overall_ns_raw / max(self.seg_weight * loss_seg_val, self.eps), 1e-12
            )
            telemetry["overall"] = {
                "cos": overall_cos,
                "conflict": 1.0 if overall_cos < 0.0 else 0.0,
                "norm_det_raw": overall_nd_raw,
                "norm_seg_raw": overall_ns_raw,
                "norm_ratio_raw": overall_nd_raw / max(overall_ns_raw, 1e-12),
                "norm_ratio_obj": obj_ratio,
            }
            for stage_name in ("C2", "C3", "C4", "C5"):
                if stage_name in stage_stats_cache:
                    nd, ns, dot = stage_stats_cache[stage_name]
                    cos = dot / max(nd * ns, 1e-12)
                    telemetry[stage_name] = {
                        "cos": cos,
                        "conflict": 1.0 if cos < 0.0 else 0.0,
                        "norm_det_raw": nd,
                        "norm_seg_raw": ns,
                        "norm_ratio_raw": nd / max(ns, 1e-12),
                    }

        # Combine g_det_raw and g_seg_raw on shared_params
        if not (self.use_db_mtl or self.use_aligned_mtl or self.use_pcgrad):
            # Exact baseline sum: g_det_raw + g_seg_raw
            with torch.no_grad():
                for p, gd, gs in zip(shared_params, g_det_raw, g_seg_raw):
                    if gd is None and gs is None:
                        continue
                    if gd is not None and gs is not None:
                        p.grad = gd + gs
                    else:
                        p.grad = gd if gd is not None else gs
            return telemetry

        # Smoothed DB-MTL via chain rule: grad(log(L_t + tau)) = (1 / (w_t * L_t + tau)) * g_t_raw
        inv_det = 1.0 / max(self.det_weight * loss_det_val + self.db_mtl_tau, self.eps) if self.use_db_mtl else 1.0
        inv_seg = 1.0 / max(self.seg_weight * loss_seg_val + self.db_mtl_tau, self.eps) if self.use_db_mtl else 1.0
        raw_norm_ref = max(loss_det_val + loss_seg_val, 1.0) if self.use_db_mtl else 2.0

        def _compute_pair_scales(
            nd_r: float,
            ns_r: float,
            dot_r: float,
            key: str,
        ) -> tuple[float, float, bool]:
            a_obj = nd_r * inv_det
            b_obj = ns_r * inv_seg
            d_obj = dot_r * inv_det * inv_seg

            if self.use_aligned_mtl:
                # Closed-form 2x2 Aligned-MTL (CVPR 2023) on DB-MTL loss-scaled gradients
                w_d, w_s = _aligned_mtl_2x2_weights(a_obj, b_obj, d_obj, eps=1e-8)
                # Preserve smooth step scale matched to DB-MTL reference magnitude
                norm_sum = max(w_d * a_obj + w_s * b_obj, 1e-8)
                target_scale = 0.5 * raw_norm_ref * (a_obj + b_obj) / norm_sum
                scale_d = w_d * target_scale
                scale_s = w_s * target_scale
                # Smooth EMA dampening of weight variance across batches
                if key not in self.stage_ema_det:
                    self.stage_ema_det[key] = scale_d
                    self.stage_ema_seg[key] = scale_s
                else:
                    beta = self.db_mtl_beta
                    self.stage_ema_det[key] = beta * self.stage_ema_det[key] + (1.0 - beta) * scale_d
                    self.stage_ema_seg[key] = beta * self.stage_ema_seg[key] + (1.0 - beta) * scale_s
                # Blend instantaneous Aligned-MTL direction (0.65) with EMA stability (0.35)
                scale_d = 0.65 * scale_d + 0.35 * self.stage_ema_det[key]
                scale_s = 0.65 * scale_s + 0.35 * self.stage_ema_seg[key]
            elif self.use_db_mtl:
                if key not in self.stage_ema_det:
                    self.stage_ema_det[key] = a_obj
                    self.stage_ema_seg[key] = b_obj
                else:
                    beta = self.db_mtl_beta
                    self.stage_ema_det[key] = beta * self.stage_ema_det[key] + (1.0 - beta) * a_obj
                    self.stage_ema_seg[key] = beta * self.stage_ema_seg[key] + (1.0 - beta) * b_obj
                target_norm = 0.5 * (self.stage_ema_det[key] + self.stage_ema_seg[key])
                scale_d = (target_norm / max(self.stage_ema_det[key], 1e-8)) * (0.5 * raw_norm_ref)
                scale_s = (target_norm / max(self.stage_ema_seg[key], 1e-8)) * (0.5 * raw_norm_ref)
            else:
                scale_d, scale_s = 1.0, 1.0

            # Cap relative amplification ratio so late-epoch near-zero loss never over-amplifies noise
            max_r = self.db_mtl_max_ratio
            rel_seg_over_det = (scale_s * inv_seg) / max(scale_d * inv_det, 1e-8)
            if rel_seg_over_det > max_r:
                scale_s *= max_r / rel_seg_over_det
            elif rel_seg_over_det < (1.0 / max_r):
                scale_d *= max_r * rel_seg_over_det

            pc_trig = False
            if self.use_pcgrad and d_obj < 0.0:
                pc_trig = True
                c_d = scale_d - scale_s * (d_obj / max(a_obj * a_obj, 1e-12))
                c_s = scale_s - scale_d * (d_obj / max(b_obj * b_obj, 1e-12))
            else:
                c_d, c_s = scale_d, scale_s

            return c_d * inv_det, c_s * inv_seg, pc_trig

        if self.stage_wise_balance and stage_indices:
            w_det_sum, w_seg_sum, w_cnt = 0.0, 0.0, 0
            any_pc = False
            with torch.no_grad():
                for st_name, idxs in stage_indices.items():
                    nd_s, ns_s, dot_s = stage_stats_cache[st_name]
                    f_det, f_seg, pc_t = _compute_pair_scales(nd_s, ns_s, dot_s, key=st_name)
                    any_pc = any_pc or pc_t
                    if st_name in ("C2", "C3", "C4", "C5"):
                        w_det_sum += f_det
                        w_seg_sum += f_seg
                        w_cnt += 1
                    for idx in idxs:
                        p = shared_params[idx]
                        gd, gs = g_det_raw[idx], g_seg_raw[idx]
                        if gd is None and gs is None:
                            continue
                        combined = torch.zeros_like(p, dtype=torch.float32)
                        if gd is not None:
                            combined.add_(gd.float(), alpha=f_det)
                        if gs is not None:
                            combined.add_(gs.float(), alpha=f_seg)
                        p.grad = combined.to(dtype=p.dtype)
            final_det = w_det_sum / max(w_cnt, 1)
            final_seg = w_seg_sum / max(w_cnt, 1)
            pc_triggered = any_pc
        else:
            final_det, final_seg, pc_triggered = _compute_pair_scales(
                overall_nd_raw, overall_ns_raw, overall_dot_raw, key="overall"
            )
            with torch.no_grad():
                for p, gd, gs in zip(shared_params, g_det_raw, g_seg_raw):
                    if gd is None and gs is None:
                        continue
                    combined = torch.zeros_like(p, dtype=torch.float32)
                    if gd is not None:
                        combined.add_(gd.float(), alpha=final_det)
                    if gs is not None:
                        combined.add_(gs.float(), alpha=final_seg)
                    p.grad = combined.to(dtype=p.dtype)

        if measure_telemetry:
            telemetry["effective_weights"] = {
                "scale_det": float(final_det),
                "scale_seg": float(final_seg),
                "pcgrad_triggered": bool(pc_triggered),
            }

        return telemetry
