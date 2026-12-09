"""Exact CPU RELEX Rank-1 Temporal Trajectory Extrapolation (Wei et al., arXiv:2605.21468)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


def extrapolate_relex_state_dicts(
    base_sd: dict[str, torch.Tensor],
    step_sds: Sequence[tuple[int, dict[str, torch.Tensor]]],
    target_step: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Extrapolate a model or LoRA state dict from early GRPO checkpoints to `target_step`.

    Works identically for full-parameter weights AND for LoRA checkpoints (or Compile -> RELEX
    where `base_sd` is the merged compiled warm-start pi_compiled!).
    Uses the exact KxK Gram-matrix rank-1 SVD per parameter tensor with least-squares temporal
    slope c(t) = slope * t.
    """
    if len(step_sds) < 2:
        raise ValueError(f"RELEX requires >= 2 early checkpoints, got {len(step_sds)}")

    steps = [int(s) for s, _ in step_sds]
    ts = torch.tensor(steps, dtype=torch.float32)
    denom_t = float((ts * ts).sum().item())
    if denom_t <= 0.0:
        raise ValueError(f"Step indices must be positive, got {steps}")

    new_sd: dict[str, torch.Tensor] = {}
    explained_vars: list[float] = []

    for k, base_w in base_sd.items():
        if not base_w.is_floating_point():
            new_sd[k] = base_w.clone()
            continue

        bw_f32 = base_w.detach().cpu().float()
        deltas = torch.stack(
            [(sd[k].detach().cpu().float() - bw_f32).reshape(-1) for _, sd in step_sds], dim=0
        )
        # Tiny KxK Gram matrix G = D D^T avoids large P-dimensional SVD
        G = deltas @ deltas.T
        eigvals, eigvecs = torch.linalg.eigh(G)
        top_val = float(eigvals[-1].clamp(min=0.0).item())
        tot_val = float(eigvals.clamp(min=0.0).sum().item())

        if top_val < 1e-18:
            new_sd[k] = base_w.clone()
            continue

        explained_vars.append(top_val / (tot_val + 1e-18))
        u1 = eigvecs[:, -1]
        v1 = (u1 @ deltas) / (top_val**0.5 + 1e-12)
        c_obs = deltas @ v1
        slope = float((ts * c_obs).sum().item()) / denom_t
        c_target = slope * float(target_step)

        target_dtype = out_dtype if out_dtype is not None else base_w.dtype
        new_sd[k] = (bw_f32 + (c_target * v1).reshape_as(bw_f32)).to(target_dtype)

    stats = {
        "n_tensors_extrapolated": len(explained_vars),
        "mean_rank1_explained_var": round(float(np.mean(explained_vars)), 6) if explained_vars else 0.0,
        "min_rank1_explained_var": round(float(np.min(explained_vars)), 6) if explained_vars else 0.0,
        "target_step": int(target_step),
        "obs_steps": steps,
    }
    return new_sd, stats


def extrapolate_relex_lora_into_base_sd(
    base_sd: dict[str, torch.Tensor],
    lora_step_sds: Sequence[tuple[int, dict[str, dict[str, torch.Tensor]]]],
    target_step: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Exact linear weight-space RELEX extrapolation for LoRA checkpoints (zero quadratic B*A distortion).

    Extrapolating `lora_A` and `lora_B` separately causes a quadratic O(T^2) blow-up in B(T) @ A(T)
    whenever both factors drift. Instead, we materialize the exact effective weight delta
    `Delta_W(t) = lora_B(t) @ lora_A(t)` per linear layer at each early checkpoint and perform
    exact rank-1 temporal extrapolation directly in weight space: W(T) = W_0 + slope * T * v_1.
    """
    if len(lora_step_sds) < 2:
        raise ValueError(f"RELEX requires >= 2 early checkpoints, got {len(lora_step_sds)}")

    steps = [int(s) for s, _ in lora_step_sds]
    ts = torch.tensor(steps, dtype=torch.float32)
    denom_t = float((ts * ts).sum().item())
    if denom_t <= 0.0:
        raise ValueError(f"Step indices must be positive, got {steps}")

    new_sd = {k: v.clone() for k, v in base_sd.items()}
    mod_names = list(lora_step_sds[0][1].keys())
    explained_vars: list[float] = []

    for mod_name in mod_names:
        w_key = f"{mod_name}.weight"
        if w_key not in base_sd:
            raise KeyError(f"LoRA module weight '{w_key}' not found in base_sd")
        bw_f32 = base_sd[w_key].detach().cpu().float()

        deltas = torch.stack(
            [
                (
                    snap[mod_name]["lora_B"].detach().cpu().float()
                    @ snap[mod_name]["lora_A"].detach().cpu().float()
                ).reshape(-1)
                for _, snap in lora_step_sds
            ],
            dim=0,
        )
        G = deltas @ deltas.T
        eigvals, eigvecs = torch.linalg.eigh(G)
        top_val = float(eigvals[-1].clamp(min=0.0).item())
        tot_val = float(eigvals.clamp(min=0.0).sum().item())

        if top_val < 1e-18:
            continue

        explained_vars.append(top_val / (tot_val + 1e-18))
        u1 = eigvecs[:, -1]
        v1 = (u1 @ deltas) / (top_val**0.5 + 1e-12)
        c_obs = deltas @ v1
        slope = float((ts * c_obs).sum().item()) / denom_t
        c_target = slope * float(target_step)

        target_dtype = out_dtype if out_dtype is not None else base_sd[w_key].dtype
        new_sd[w_key] = (bw_f32 + (c_target * v1).reshape_as(bw_f32)).to(target_dtype)

    stats = {
        "n_tensors_extrapolated": len(explained_vars),
        "mean_rank1_explained_var": round(float(np.mean(explained_vars)), 6) if explained_vars else 0.0,
        "min_rank1_explained_var": round(float(np.min(explained_vars)), 6) if explained_vars else 0.0,
        "target_step": int(target_step),
        "obs_steps": steps,
    }
    return new_sd, stats
