"""Absorption-filtered targets, causal factorial masks, and Step-0 shift diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ArmConfig:
    name: str
    shift_mode: str  # "raw_rl" | "af"
    mask_mode: str   # "alltok" | "fork" | "random" | "routine"
    fork_frac: float = 0.20


FACTORIAL_ARMS: tuple[ArmConfig, ...] = (
    ArmConfig("alltok_raw_rl", shift_mode="raw_rl", mask_mode="alltok", fork_frac=1.0),
    ArmConfig("alltok_af", shift_mode="af", mask_mode="alltok", fork_frac=1.0),
    ArmConfig("fork20_raw_rl", shift_mode="raw_rl", mask_mode="fork", fork_frac=0.20),
    ArmConfig("fork20_af", shift_mode="af", mask_mode="fork", fork_frac=0.20),
    ArmConfig("random20_af", shift_mode="af", mask_mode="random", fork_frac=0.20),
    ArmConfig("routine80_af", shift_mode="af", mask_mode="routine", fork_frac=0.20),
)


def compute_delta_af(
    lp_m2: torch.Tensor,
    lp_m1_base: torch.Tensor,
    lp_m1_rl: torch.Tensor,
    *,
    clip_val: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute clamped legacy shift Delta_RL, generational shift Delta_gen, and residual Delta_AF.

    All inputs have shape (T, K) over the student's top-K token indices.
    On coordinates where Delta_gen and Delta_RL share the same sign, Delta_AF soft-thresholds
    the already-absorbed portion: sign(d_rl) * max(|d_rl| - |d_gen|, 0).
    On opposite-sign / orthogonal coordinates, Delta_AF preserves full d_rl.
    """
    d_rl = torch.clamp(lp_m1_rl - lp_m1_base, -clip_val, clip_val)
    d_gen = lp_m2 - lp_m1_base
    same_sign = (d_gen * d_rl) > 0
    d_same = torch.sign(d_rl) * torch.clamp(d_rl.abs() - d_gen.abs(), min=0.0)
    d_af = torch.where(same_sign, d_same, d_rl)
    return d_rl, d_gen, d_af


def build_token_mask(
    entropies: torch.Tensor,
    *,
    mask_mode: str,
    fork_frac: float = 0.20,
    seed: int = 42,
) -> tuple[torch.Tensor, float]:
    """Build a boolean shift mask over all flattened tokens across the prefix buffer.

    Returns (mask, tau) where mask[t] == True means token t receives the policy shift,
    and mask[t] == False means token t is anchored strictly to M2_base (p_tgt = p_2).

    Modes:
      - "alltok":  every token shifted (100%).
      - "fork":    top `fork_frac` highest-entropy tokens shifted.
      - "random":  exact same token count as "fork", sampled uniformly without replacement.
      - "routine": exact complement of "fork" (bottom 1 - fork_frac tokens shifted, forks anchored).
    """
    n_toks = int(entropies.numel())
    if n_toks == 0:
        raise ValueError("entropies tensor must be non-empty")
    if not (0.0 < fork_frac <= 1.0):
        raise ValueError(f"fork_frac must be in (0, 1], got {fork_frac}")

    if mask_mode == "alltok":
        return torch.ones(n_toks, dtype=torch.bool), float(entropies.min().item())

    # Exact top-k count ensures fork and random have identical active token budgets
    k_fork = max(1, min(n_toks, int(round(n_toks * fork_frac))))
    sorted_vals, sorted_idx = torch.sort(entropies, descending=True, stable=True)
    tau = float(sorted_vals[k_fork - 1].item())

    fork_mask = torch.zeros(n_toks, dtype=torch.bool)
    fork_mask[sorted_idx[:k_fork]] = True

    if mask_mode == "fork":
        return fork_mask, tau
    if mask_mode == "routine":
        return ~fork_mask, tau
    if mask_mode == "random":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        perm = torch.randperm(n_toks, generator=gen)
        rand_mask = torch.zeros(n_toks, dtype=torch.bool)
        rand_mask[perm[:k_fork]] = True
        return rand_mask, tau

    raise ValueError(f"Unknown mask_mode: {mask_mode}")


def build_target_probs(
    seqs: Sequence[dict[str, Any]],
    *,
    shift_mode: str,
    mask_mode: str,
    fork_frac: float = 0.20,
    clip_val: float = 3.0,
    seed: int = 42,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Build per-sequence top-K target probability tensors p_tgt for a given factorial arm.

    Each sequence dict in `seqs` must contain:
      - "ent_m2":     (T,) float32 full-vocab entropy of M2_base
      - "lp_m2":      (T, K) float32 log-probs of M2_base at top-K indices
      - "lp_m1_base": (T, K) float32 log-probs of M1_base at same indices
      - "lp_m1_rl":   (T, K) float32 log-probs of M1_RL at same indices
    """
    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    flat_mask, tau = build_token_mask(all_ent, mask_mode=mask_mode, fork_frac=fork_frac, seed=seed)

    targets: list[torch.Tensor] = []
    offset = 0
    active_tokens = 0
    total_tokens = int(all_ent.numel())

    for s in seqs:
        t_len = int(s["ent_m2"].shape[0])
        m = flat_mask[offset : offset + t_len]
        offset += t_len
        active_tokens += int(m.sum().item())

        lp_m2 = s["lp_m2"].float()
        p_m2 = F.softmax(lp_m2, dim=-1)
        d_rl, _, d_af = compute_delta_af(
            lp_m2, s["lp_m1_base"].float(), s["lp_m1_rl"].float(), clip_val=clip_val
        )
        if shift_mode == "raw_rl":
            shift = d_rl
        elif shift_mode == "af":
            shift = d_af
        else:
            raise ValueError(f"Unknown shift_mode: {shift_mode}")

        p_shifted = F.softmax(lp_m2 + shift, dim=-1)
        p_tgt = torch.where(m.unsqueeze(-1), p_shifted, p_m2)
        targets.append(p_tgt)

    stats = {
        "total_tokens": total_tokens,
        "active_tokens": active_tokens,
        "active_frac": round(active_tokens / max(1, total_tokens), 6),
        "fork_tau": round(tau, 6),
    }
    return targets, stats


def compute_shift_diagnostics(
    seqs: Sequence[dict[str, Any]],
    *,
    fork_frac: float = 0.20,
    clip_val: float = 3.0,
) -> dict[str, float]:
    """Compute zero-label Step-0 diagnostics from the cached prefix buffer.

    Includes median fork |Delta_RL| (used by Step 5's automatic 1R vs 2R trigger)
    and top-K absorbed energy fraction on forks vs routine tokens.
    """
    all_ent = torch.cat([s["ent_m2"].float() for s in seqs], dim=0)
    fork_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    d_rl_top1, d_af_top1 = [], []
    d_rl_exp, d_af_exp = [], []
    for s in seqs:
        lp_m2 = s["lp_m2"].float()
        p_m2 = F.softmax(lp_m2, dim=-1)
        d_rl, _, d_af = compute_delta_af(
            lp_m2, s["lp_m1_base"].float(), s["lp_m1_rl"].float(), clip_val=clip_val
        )
        d_rl_top1.append(d_rl[:, 0].abs())
        d_af_top1.append(d_af[:, 0].abs())
        # Probability-weighted expected |shift| over top-K under M2_base
        d_rl_exp.append((p_m2 * d_rl.abs()).sum(dim=-1))
        d_af_exp.append((p_m2 * d_af.abs()).sum(dim=-1))

    flat_rl = torch.cat(d_rl_exp, dim=0)
    flat_af = torch.cat(d_af_exp, dim=0)
    flat_rl_top1 = torch.cat(d_rl_top1, dim=0)
    flat_af_top1 = torch.cat(d_af_top1, dim=0)

    fork_rl = flat_rl[fork_mask]
    fork_af = flat_af[fork_mask]
    rout_rl = flat_rl[~fork_mask]
    rout_af = flat_af[~fork_mask]

    fork_abs = 1.0 - float(fork_af.sum().item()) / max(float(fork_rl.sum().item()), 1e-12)
    rout_abs = 1.0 - float(rout_af.sum().item()) / max(float(rout_rl.sum().item()), 1e-12)
    fork_abs_top1 = 1.0 - float(flat_af_top1[fork_mask].sum().item()) / max(
        float(flat_rl_top1[fork_mask].sum().item()), 1e-12
    )

    return {
        "n_seqs": len(seqs),
        "total_tokens": int(all_ent.numel()),
        "mean_entropy_m2": round(float(all_ent.mean().item()), 5),
        "fork_tau_80": round(tau, 5),
        "median_abs_delta_rl_forks": round(float(fork_rl.median().item()), 5),
        "mean_abs_delta_rl_forks": round(float(fork_rl.mean().item()), 5),
        "raw_absorbed_frac_forks": round(fork_abs, 5),
        "raw_absorbed_frac_forks_top1": round(fork_abs_top1, 5),
        "raw_absorbed_frac_routine": round(rout_abs, 5),
    }
