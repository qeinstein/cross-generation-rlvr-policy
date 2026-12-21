"""RELEX: rank-1 temporal trajectory extrapolation (Wei et al., arXiv:2605.21468), faithful reimplementation.

Published algorithm (paper Alg. 2 and github.com/weizhepei/RELEX scripts/svd_extrapolation.py), per tensor:
  1. Deltas from the initial weights for EVERY observed step t = 1..T_cut: Delta_t = W_t - W_0
     (W_0 anchors the deltas but is not itself a row), stacked as M in R^{T_cut x d}. No centering.
  2. SVD of M (via the T_cut x T_cut Gram matrix); keep the top right singular vector v_1.
  3. Coefficients c_t = <Delta_t, v_1>.
  4. Affine least squares over all observed points: c(t) = a t + b (with intercept).
  5. W_hat_T = W_0 + c(T) v_1, computed in fp32 and cast to bf16.

The earlier implementation in this repo used only two checkpoints (steps 15 and 20) and a fit through the
origin, i.e. no temporal denoising and a different line; that is NOT the published method and produced
extrapolations below the very checkpoints they were fitted on. Callers must pass the full consecutive
prefix of checkpoints (steps 1..T_cut).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def _affine_ols(ts: torch.Tensor, cs: torch.Tensor) -> tuple[float, float]:
    """Least-squares slope and intercept of c(t) = a t + b (float64)."""
    t = ts.detach().double().cpu()
    c = cs.detach().double().cpu()
    t_mean = t.mean()
    var = ((t - t_mean) ** 2).sum()
    if float(var) <= 0.0:
        raise ValueError("RELEX needs at least two distinct observed steps")
    a = float(((t - t_mean) * (c - c.mean())).sum() / var)
    b = float(c.mean() - a * t_mean)
    return a, b


def _check_steps(steps: Sequence[int]) -> torch.Tensor:
    if len(steps) < 2:
        raise ValueError(f"RELEX requires >= 2 observed checkpoints, got {len(steps)}")
    if len(set(steps)) != len(steps) or min(steps) < 1:
        raise ValueError(f"Observed steps must be distinct positive integers, got {steps}")
    return torch.tensor([float(s) for s in steps], dtype=torch.float64)


def _rank1_from_gram(G: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Top eigenpair of the KxK Gram matrix: (u_1, sigma_1, explained variance)."""
    eigvals, eigvecs = torch.linalg.eigh(G.double())
    top = float(eigvals[-1].clamp(min=0.0))
    tot = float(eigvals.clamp(min=0.0).sum())
    return eigvecs[:, -1], top**0.5, top / (tot + 1e-30)


def _stats(explained: list[float], target_step: int, steps: Sequence[int]) -> dict:
    return {
        "algorithm": "relex_wei2026_affine_ols_rank1",
        "n_tensors_extrapolated": len(explained),
        "mean_rank1_explained_var": round(float(np.mean(explained)), 6) if explained else 0.0,
        "min_rank1_explained_var": round(float(np.min(explained)), 6) if explained else 0.0,
        "target_step": int(target_step),
        "obs_steps": [int(s) for s in steps],
        "n_obs": len(steps),
    }


def extrapolate_relex_state_dicts(
    base_sd: dict[str, torch.Tensor],
    step_sds: Sequence[tuple[int, dict[str, torch.Tensor]]],
    target_step: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Full-parameter RELEX: extrapolate every floating tensor from checkpoints at steps 1..T_cut."""
    steps = [int(s) for s, _ in step_sds]
    ts = _check_steps(steps)
    new_sd: dict[str, torch.Tensor] = {}
    explained: list[float] = []
    for k, base_w in base_sd.items():
        if not base_w.is_floating_point():
            new_sd[k] = base_w.clone()
            continue
        w0 = base_w.detach().cpu().float()
        M = torch.stack([(sd[k].detach().cpu().float() - w0).reshape(-1) for _, sd in step_sds], dim=0)
        u1, sigma, ev = _rank1_from_gram(M @ M.T)
        target_dtype = out_dtype if out_dtype is not None else base_w.dtype
        if sigma < 1e-12:  # tensor never moved
            new_sd[k] = base_w.clone().to(target_dtype)
            continue
        explained.append(ev)
        v1 = (u1.float() @ M) / sigma  # unit-norm top right singular vector
        c = sigma * u1  # c_t = <Delta_t, v1>
        a, b = _affine_ols(ts, c)
        c_T = a * float(target_step) + b
        new_sd[k] = (w0 + (c_T * v1).reshape_as(w0)).to(target_dtype)
    return new_sd, _stats(explained, target_step, steps)


@torch.no_grad()
def extrapolate_relex_lora_into_base_sd(
    base_sd: dict[str, torch.Tensor],
    lora_step_sds: Sequence[tuple[int, dict[str, dict[str, torch.Tensor]]]],
    target_step: int,
    *,
    out_dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """RELEX for LoRA training, exact in weight space and computed in factor space.

    The trained weight at step t is W_0 + B_t A_t (W_0 = warm-start weights, e.g. the merged compiled
    policy for Compile -> RELEX), so Delta_t = B_t A_t. With B = [B_1 .. B_K] (out x Kr) and
    A = [A_1; ..; A_K] (Kr x in), the Gram matrix <Delta_i, Delta_j> is the block-sum of
    (B^T B) * (A A^T)^T, and the extrapolated delta c(T) v_1 = sum_j w_j B_j A_j with
    w_j = c(T) u_1[j] / sigma_1, i.e. one (out x Kr) @ (Kr x in) product. Identical to the dense
    computation but never materializes K full-size deltas.
    """
    steps = [int(s) for s, _ in lora_step_sds]
    ts = _check_steps(steps)
    K = len(steps)
    dev = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    new_sd = dict(base_sd)  # untouched tensors are shared (never mutated); updated ones are new tensors
    explained: list[float] = []
    for mod_name in lora_step_sds[0][1].keys():
        w_key = f"{mod_name}.weight"
        if w_key not in base_sd:
            raise KeyError(f"LoRA module weight '{w_key}' not found in base_sd")
        Bs = [snap[mod_name]["lora_B"].to(dev, torch.float32) for _, snap in lora_step_sds]
        As = [snap[mod_name]["lora_A"].to(dev, torch.float32) for _, snap in lora_step_sds]
        r = As[0].shape[0]
        Bc = torch.cat(Bs, dim=1)  # (out, K r)
        Ac = torch.cat(As, dim=0)  # (K r, in)
        P = (Bc.T @ Bc) * (Ac @ Ac.T).T  # (K r, K r); block (i, j) sums to <B_i A_i, B_j A_j>
        G = P.reshape(K, r, K, r).sum(dim=(1, 3))
        u1, sigma, ev = _rank1_from_gram(G)
        if sigma < 1e-12:
            continue
        explained.append(ev)
        c = sigma * u1
        a, b = _affine_ols(ts, c)
        c_T = a * float(target_step) + b
        w = (c_T * u1 / sigma).to(torch.float32)  # weight of each Delta_j in c(T) v_1
        delta = (Bc * w.repeat_interleave(r).unsqueeze(0)) @ Ac
        target_dtype = out_dtype if out_dtype is not None else base_sd[w_key].dtype
        w0 = base_sd[w_key].to(dev, torch.float32)
        new_sd[w_key] = (w0 + delta).to(target_dtype).cpu()
        del Bs, As, Bc, Ac, P, delta, w0
    return new_sd, _stats(explained, target_step, steps)


@torch.no_grad()
def extrapolate_relex_lora_inplace(
    model: torch.nn.Module,
    lora_step_sds: Sequence[tuple[int, dict[str, dict[str, torch.Tensor]]]],
    target_step: int,
    *,
    device: str | torch.device | None = None,
) -> dict:
    """In-place GPU RELEX for LoRA training directly onto an unwrapped base model W_0.

    Mathematically identical to `extrapolate_relex_lora_into_base_sd`, while eliminating both
    the 29.5 GB `base_sd_cpu` copy and the 24 GB `relex_sd` output copy (saving ~53.5 GB RAM on 14B!).
    """
    steps = [int(s) for s, _ in lora_step_sds]
    ts = _check_steps(steps)
    K = len(steps)
    dev = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    named_mods = dict(model.named_modules())
    explained: list[float] = []
    for mod_name in lora_step_sds[0][1].keys():
        mod = named_mods.get(mod_name)
        if mod is None or not hasattr(mod, "weight"):
            raise KeyError(f"LoRA module '{mod_name}' not found in unwrapped model")
        Bs = [snap[mod_name]["lora_B"].to(dev, torch.float32) for _, snap in lora_step_sds]
        As = [snap[mod_name]["lora_A"].to(dev, torch.float32) for _, snap in lora_step_sds]
        r = As[0].shape[0]
        Bc = torch.cat(Bs, dim=1)
        Ac = torch.cat(As, dim=0)
        P = (Bc.T @ Bc) * (Ac @ Ac.T).T
        G = P.reshape(K, r, K, r).sum(dim=(1, 3))
        u1, sigma, ev = _rank1_from_gram(G)
        if sigma < 1e-12:
            del Bs, As, Bc, Ac, P
            continue
        explained.append(ev)
        c = sigma * u1
        a, b = _affine_ols(ts, c)
        c_T = a * float(target_step) + b
        w = (c_T * u1 / sigma).to(torch.float32)
        delta = (Bc * w.repeat_interleave(r).unsqueeze(0)) @ Ac
        w_param = mod.weight.data
        w_updated = (w_param.to(dev, torch.float32) + delta).to(device=w_param.device, dtype=w_param.dtype)
        w_param.copy_(w_updated)
        del Bs, As, Bc, Ac, P, delta, w_updated
    return _stats(explained, target_step, steps)


@torch.no_grad()
def extrapolate_relex_lora_to_safetensors_dir(
    base_model: str,
    lora_step_sds: Sequence[tuple[int, dict[str, dict[str, torch.Tensor]]]],
    target_step: int,
    out_dir: str,
    *,
    revision: str | None = None,
    device: str | torch.device | None = None,
) -> tuple[bool, dict]:
    """Compute exact factor-space RELEX deltas on GPU and patch `base_model` shards into `out_dir`.

    Never mutates any loaded `student` model, symlinks untouched shards/configs/tokenizers, and writes
    modified shards in ~2-4s. Returns `(True, stats)` on success, or `(False, stats)` if `base_model`
    cannot be patched directly via safetensors (caller falls back to HF load + in-place RELEX).
    """
    from src.eval_harness.model_loader import _patch_safetensors_dir

    steps = [int(s) for s, _ in lora_step_sds]
    ts = _check_steps(steps)
    K = len(steps)
    dev = torch.device(device) if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    deltas: dict[str, torch.Tensor] = {}
    explained: list[float] = []
    for mod_name in lora_step_sds[0][1].keys():
        r = lora_step_sds[0][1][mod_name]["lora_A"].shape[0]
        # Concatenate on CPU first -> 20x fewer H2D transfers at half the PCIe bytes!
        Bc = torch.cat([snap[mod_name]["lora_B"] for _, snap in lora_step_sds], dim=1).to(dev, non_blocking=True).float()
        Ac = torch.cat([snap[mod_name]["lora_A"] for _, snap in lora_step_sds], dim=0).to(dev, non_blocking=True).float()
        P = (Bc.T @ Bc) * (Ac @ Ac.T).T
        G = P.reshape(K, r, K, r).sum(dim=(1, 3))
        u1, sigma, ev = _rank1_from_gram(G.cpu())
        if sigma < 1e-12:
            del Bc, Ac, P
            continue
        explained.append(ev)
        c = sigma * u1
        a, b = _affine_ols(ts, c)
        c_T = a * float(target_step) + b
        w = (c_T * u1 / sigma).to(device=dev, dtype=torch.float32)
        delta = ((Bc * w.repeat_interleave(r).unsqueeze(0)) @ Ac).to(device="cpu", dtype=torch.bfloat16)
        wkey = mod_name if mod_name.endswith(".weight") else f"{mod_name}.weight"
        deltas[wkey] = delta
        del Bc, Ac, P
    stats = _stats(explained, target_step, steps)
    ok = _patch_safetensors_dir(base_model, revision, deltas, out_dir)
    del deltas
    return ok, stats
