"""Pure-PyTorch online GRPO, tuned Direct-OPD, and S2D-OPD token-level losses (Steps 9-10, 15)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_grpo_advantages(
    rewards: torch.Tensor,
    *,
    dr_grpo: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-relative GRPO advantages for shape (B, G) binary/scalar rewards.

    Returns exact zero advantage whenever all G rollouts in a group have identical reward
    (Proposition 1 zero-signal property). When `dr_grpo=True`, omits std division (Dr. GRPO)
    to avoid difficulty bias; when `dr_grpo=False`, divides by group std + eps.
    """
    r = rewards.float()
    mean = r.mean(dim=-1, keepdim=True)
    centered = r - mean
    if dr_grpo:
        return centered
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    # Zero out groups with zero variance cleanly
    return torch.where(std > eps, centered / (std + eps), torch.zeros_like(centered))


def compute_grpo_loss(
    lp_cur: torch.Tensor,
    lp_old: torch.Tensor,
    lp_ref: torch.Tensor,
    advantages: torch.Tensor,
    resp_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped GRPO surrogate loss with Schulman unbiased reverse-KL penalty to `lp_ref`.

    Crucial Gate C fix (`Compile -> RELEX`): pass `lp_ref` from the compiled warm-start
    policy pi_compiled (NOT frozen M2_base) so KL regularization stabilizes GRPO without
    pulling weights backward toward uncompiled Base.
    """
    mask = resp_mask.float()
    denom = mask.sum().clamp_min(1.0)

    log_ratio = (lp_cur - lp_old).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1) if advantages.ndim == 1 else advantages

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / denom

    # Unbiased non-negative Schulman KL estimator: exp(ref - cur) - (ref - cur) - 1
    kl_diff = (lp_ref - lp_cur).clamp(-10.0, 10.0)
    kl_tok = torch.exp(kl_diff) - kl_diff - 1.0
    kl_mean = (kl_tok * mask).sum() / denom

    total = pg_loss + kl_coef * kl_mean
    metrics = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_mean": float(kl_mean.detach().item()),
        "total_loss": float(total.detach().item()),
    }
    return total, metrics


def compute_direct_opd_loss(
    lg_cur_k: torch.Tensor,
    lp_m2_k: torch.Tensor,
    lp_m1_base_k: torch.Tensor,
    lp_m1_rl_k: torch.Tensor,
    resp_mask: torch.Tensor,
    *,
    shift_clip: float = 3.0,
    shift_scale: float = 1.0,
    kl_coef: float = 0.0,
    kl_direction: str = "reverse",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Tuned Online Direct-OPD loss on top-K support of student rollouts.

    Target: p_tgt = softmax(lp_m2_k + shift_scale * clip(lp_m1_rl_k - lp_m1_base_k, -c, c)).
    Supports both `reverse` KL (standard OPD: KL(pi_theta || p_tgt)) and `forward` KL
    (KL(p_tgt || pi_theta)), plus tunable `shift_clip`, `shift_scale`, and optional
    `kl_coef * KL(pi_theta || p_m2_base)` anchor regularization to prevent entropy collapse.
    """
    mask = resp_mask.float()
    denom = mask.sum().clamp_min(1.0)

    d_rl = torch.clamp(lp_m1_rl_k.float() - lp_m1_base_k.float(), -shift_clip, shift_clip) * shift_scale
    lp_base = F.log_softmax(lp_m2_k.float(), dim=-1)
    lp_tgt = F.log_softmax(lp_m2_k.float() + d_rl, dim=-1)
    p_tgt = lp_tgt.exp()

    lp_stu = F.log_softmax(lg_cur_k.float(), dim=-1)
    p_stu = lp_stu.exp()

    if kl_direction == "reverse":
        kl_tok = (p_stu * (lp_stu - lp_tgt)).sum(dim=-1)
    elif kl_direction == "forward":
        kl_tok = (p_tgt * (lp_tgt - lp_stu)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown kl_direction: {kl_direction}")

    opd_loss = (kl_tok * mask).sum() / denom
    base_kl_tok = (p_stu * (lp_stu - lp_base)).sum(dim=-1)
    base_kl = (base_kl_tok * mask).sum() / denom
    total = opd_loss + float(kl_coef) * base_kl
    return total, {
        "opd_kl": float(opd_loss.detach().item()),
        "base_kl": float(base_kl.detach().item()),
        "total_loss": float(total.detach().item()),
        "mean_abs_shift": float((d_rl.abs().mean(dim=-1) * mask).sum().item() / denom.item()),
    }


def compute_s2d_opd_loss(
    lg_cur_k: torch.Tensor,
    lp_m2_k: torch.Tensor,
    lp_m1_base_k: torch.Tensor,
    lp_m1_rl_k: torch.Tensor,
    resp_mask: torch.Tensor,
    *,
    keep_frac: float = 0.20,
    shift_clip: float = 3.0,
    shift_scale: float = 1.0,
    kl_coef: float = 0.0,
    kl_direction: str = "reverse",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Online S2D-OPD loss (Not Every Token Is Worth Distilling, Sept 2026).

    Computes per-token divergence between student policy and Direct-OPD target, then masks
    out low-divergence tokens (retaining only the top `keep_frac` highest-divergence valid
    tokens per batch) during gradient backpropagation, with optional `kl_coef` anchor to M2_base.
    """
    valid = resp_mask.bool()
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        zero = lg_cur_k.sum() * 0.0
        return zero, {"s2d_kl": 0.0, "base_kl": 0.0, "active_frac": 0.0}

    d_rl = torch.clamp(lp_m1_rl_k.float() - lp_m1_base_k.float(), -shift_clip, shift_clip) * shift_scale
    lp_base = F.log_softmax(lp_m2_k.float(), dim=-1)
    lp_tgt = F.log_softmax(lp_m2_k.float() + d_rl, dim=-1)
    p_tgt = lp_tgt.exp()

    lp_stu = F.log_softmax(lg_cur_k.float(), dim=-1)
    p_stu = lp_stu.exp()

    if kl_direction == "reverse":
        kl_tok = (p_stu * (lp_stu - lp_tgt)).sum(dim=-1)
    elif kl_direction == "forward":
        kl_tok = (p_tgt * (lp_tgt - lp_stu)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown kl_direction: {kl_direction}")

    # Select top `keep_frac` highest-divergence valid tokens (detached selection mask)
    with torch.no_grad():
        scores = torch.where(valid, kl_tok.detach(), torch.full_like(kl_tok, -1e9))
        k_keep = max(1, min(n_valid, int(round(n_valid * keep_frac))))
        flat_scores = scores.reshape(-1)
        topk_idx = torch.topk(flat_scores, k=k_keep, largest=True).indices
        sel_mask = torch.zeros_like(flat_scores, dtype=torch.bool)
        sel_mask[topk_idx] = True
        sel_mask = sel_mask.reshape_as(valid) & valid

    sel_f = sel_mask.float()
    s2d_loss = (kl_tok * sel_f).sum() / sel_f.sum().clamp_min(1.0)
    mask_f = valid.float()
    base_kl = ((p_stu * (lp_stu - lp_base)).sum(dim=-1) * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    total = s2d_loss + float(kl_coef) * base_kl
    return total, {
        "s2d_kl": float(s2d_loss.detach().item()),
        "base_kl": float(base_kl.detach().item()),
        "total_loss": float(total.detach().item()),
        "active_frac": round(float(sel_f.sum().item()) / n_valid, 5),
    }
