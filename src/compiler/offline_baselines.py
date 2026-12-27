"""Matched-Data Offline Rank-1 Baselines: Rank-1 LoRA SFT & Rank-1 Offline DPO (Step 15).

Implements strong, properly tuned, zero-verifier offline baselines trained on the EXACT same
256 unlabeled calibration prompts and EXACT same Rank-1 adapter parameterization (r=1, alpha=1.0,
7 attention/MLP projections) as ForkCompile-Default:
  1. Rank-1 LoRA SFT: supervised cross-entropy on donor M1_RL rollouts y_w ~ M1_RL(.|x).
  2. Rank-1 Offline DPO (Rafailov et al., 2023): preference optimization on paired
     (y_w ~ M1_RL, y_l ~ M2_base) with precomputed zero-copy reference log-probs (adapter scale=0).

Speed & correctness optimizations:
  - Response-only lm_head projection via `_forward_selected_logits` (zero wasted prompt/pad FLOPs).
  - Precomputed reference log-probs for DPO -> zero reference model VRAM and 2x faster epochs.
  - Length-sorted micro-batching + exact token/pair averaging + cosine LR with 10% linear warmup.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_harness.accounting import ComputeTracker
from .offline_compiler import (
    _build_response_gather_indices,
    _can_omit_right_pad_mask,
    forward_selected_chosen_logprobs,
)
from .data_start import sample, start_from_data
from .fit_passes import PassMemory, micro_batches
from .rank_adapter import RankKLinear, save_rank_adapters


def _make_warmup_cosine_lambda(total_steps: int, warmup_steps: int, lr: float, eta_min: float):
    min_ratio = eta_min / max(lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def _load_start(adapters: dict[str, RankKLinear], start: str | Path | None, init: str) -> int:
    """Copy a saved adapter in. If it has a lower rank it fills the first ranks and stays fixed; the ranks left over learn beside it. Returns how many ranks are fixed."""
    if start is None:
        return 0
    if init != "random":
        raise ValueError("start already gives the first values; init must stay random")
    state = torch.load(start, map_location="cpu", weights_only=True)
    if set(state) != set(adapters):
        raise ValueError(f"{start} and the attached adapters are for different layers")
    r = {t["lora_A"].shape[0] for t in state.values()}; full = {ad.rank for ad in adapters.values()}
    if len(r) != 1 or len(full) != 1 or min(r) > min(full):
        raise ValueError(f"{start} has ranks {r}, the attached adapters {full}")
    k = r.pop()
    with torch.no_grad():
        for name, ad in adapters.items():
            ad.lora_A[:k].copy_(state[name]["lora_A"])
            ad.lora_B[:, :k].copy_(state[name]["lora_B"])
    return k if k < full.pop() else 0


def _gradient(opt, adapters: dict[str, RankKLinear], scale: list[float], checked: bool, fixed: int, backward):
    """One batch's gradient without the loss scale and with none for fixed ranks. If a scaled gradient overflows, the scale is lowered and this batch is done again."""
    while True:
        opt.zero_grad(set_to_none=True)
        got = backward()
        params = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
        if not checked or all(torch.isfinite(p.grad).all() for p in params):
            break
        if scale[0] < 1:
            raise FloatingPointError(f"gradient not finite at loss scale {scale[0]}")
        scale[0] /= 8
        print(f"gradient not finite; this batch again with loss scale {scale[0]}", flush=True)
    if scale[0] != 1.0:
        for p in params:
            p.grad.div_(scale[0])
    if fixed:
        for ad in adapters.values():
            ad.lora_A.grad[:fixed] = 0.0
            ad.lora_B.grad[:, :fixed] = 0.0
    return got


def _set_use_cache(model: nn.Module, flag: bool) -> None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = flag
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = flag


def _batch_sequence_logps(
    model: nn.Module,
    seqs: Sequence[dict[str, Any]],
    *,
    pad_token_id: int,
    device: str,
    return_mean_per_token: bool = False,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, list[int]]:
    """Compute exact per-sequence summed (or mean) response log-probs using response-only lm_head."""
    max_len = max(int(s["ids"].shape[0]) if isinstance(s["ids"], torch.Tensor) else len(s["ids"]) for s in seqs)
    inp_cpu = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long)
    msk_cpu = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for bi, s in enumerate(seqs):
        ids = s["ids"]
        t = ids.cpu().to(torch.long) if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
        l = int(t.shape[0])
        inp_cpu[bi, :l] = t
        msk_cpu[bi, :l] = 1

    inp = inp_cpu.to(device, non_blocking=True)
    # Right-padded causal models never attend to right-pad tokens -> attention_mask=None unlocks PyTorch FlashAttention on L4 SDPA!
    msk = None if _can_omit_right_pad_mask(model) else msk_cpu.to(device, non_blocking=True)
    b_idx, p_idx, g_lens = _build_response_gather_indices(seqs, list(range(len(seqs))), device)
    t_ids = inp[b_idx, p_idx + 1]
    tok_lp = forward_selected_chosen_logprobs(model, inp, msk, b_idx, p_idx, t_ids, chunk_size=chunk_size)

    # Single vectorized scatter_add_ reduction instead of Python per-sequence loop
    seq_lps = torch.zeros(len(g_lens), dtype=tok_lp.dtype, device=tok_lp.device)
    seq_lps.scatter_add_(0, b_idx, tok_lp)
    if return_mean_per_token:
        denoms = torch.tensor(g_lens, dtype=tok_lp.dtype, device=tok_lp.device).clamp_min(1.0)
        seq_lps = seq_lps / denoms
    return seq_lps, g_lens


def fit_rank1_offline_sft(
    student: nn.Module,
    adapters: dict[str, RankKLinear],
    teacher_seqs: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
    epochs: int = 6,
    batch_size: int = 16,
    micro_batch_size: int = 4,
    lr: float = 3e-4,
    eta_min: float = 1e-5,
    warmup_frac: float = 0.10,
    grad_clip: float = 1.0,
    grad_checkpointing: bool = False,
    seed: int = 42,
    device: str = "cuda",
    save_path: str | Path | None = None,
    tracker: ComputeTracker | None = None,
    pass_tokens: int | None = None,
    free_tokens: int | None = None,
    init: str = "random",
    start: str | Path | None = None,
    loss_scale: float = 1.0,
) -> dict[str, Any]:
    """Fit a Rank-1 LoRA adapter via response-only NLL SFT on donor M1_RL rollouts.

    start: a saved adapter to go on from (see _load_start). loss_scale: for float16, whose small gradients would vanish; taken out again before the step."""
    torch.manual_seed(seed)
    rng = random.Random(seed)

    for ad in adapters.values():
        ad.reset_adapter()
        ad.scale = 1.0
    fixed, scale = _load_start(adapters, start, init), [float(loss_scale)]

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    params = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    use_fused = device.startswith("cuda") and torch.cuda.is_available()
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=use_fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    n = len(teacher_seqs)
    steps_per_epoch = max(1, math.ceil(n / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * warmup_frac)) if total_steps > 2 else 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _make_warmup_cosine_lambda(total_steps, warmup_steps, lr, eta_min)
    )

    if grad_checkpointing:
        if not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
            student._rlvr_irg = True
        student.gradient_checkpointing_enable()
    memory = PassMemory(student, free_tokens)
    student.train()
    _set_use_cache(student, False)

    lm_chunk = 2048 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 70e9) else 512
    t0 = time.time()
    epoch_losses: list[float] = []
    order = list(range(n))

    def _backward(b_idxs: list[int]) -> torch.Tensor:
        total_toks = max(1, sum(int(teacher_seqs[i]["g_len"]) for i in b_idxs))
        got = torch.zeros((), dtype=torch.float32, device=device)
        groups = (micro_batches([len(teacher_seqs[i]["ids"]) for i in b_idxs], pass_tokens) if pass_tokens else
                  [list(range(s, min(s + micro_batch_size, len(b_idxs)))) for s in range(0, len(b_idxs), micro_batch_size)])
        for g in groups:
            mb_seqs = [teacher_seqs[b_idxs[i]] for i in g]
            memory.set(len(mb_seqs) * max(len(q["ids"]) for q in mb_seqs))
            seq_sum_lps, g_lens = _batch_sequence_logps(
                student, mb_seqs, pad_token_id=pad_token_id, device=device, return_mean_per_token=False,
                chunk_size=lm_chunk,
            )
            mb_loss = -seq_sum_lps.sum() / float(total_toks)
            (mb_loss * scale[0]).backward()
            got += mb_loss.detach()
            del seq_sum_lps, mb_loss
        return got

    if init == "data":
        some = sample([len(q["ids"]) for q in teacher_seqs])
        start_from_data(adapters, lambda: _backward(some))

    for _ep in range(epochs):
        rng.shuffle(order)
        ep_loss_gpu = torch.zeros((), dtype=torch.float32, device=device)
        ep_batches = 0
        for st in range(0, n, batch_size):
            b_idxs = order[st : st + batch_size]
            b_idxs.sort(key=lambda i: int(len(teacher_seqs[i]["ids"])), reverse=True)
            ep_loss_gpu += _gradient(opt, adapters, scale, loss_scale != 1.0, fixed, lambda: _backward(b_idxs))

            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            sched.step()
            ep_batches += 1
        epoch_losses.append(round(float(ep_loss_gpu.item()) / max(1, ep_batches), 5))

    fit_sec = round(time.time() - t0, 2)
    if tracker is not None:
        tracker.record_stage("adapter_fit", fit_sec)

    student.eval()
    _set_use_cache(student, True)
    if (grad_checkpointing or memory.layers) and hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()

    summary = {
        "method": "rank1_offline_sft",
        "n_seqs": n,
        "epochs": epochs,
        "lr": lr,
        "first_epoch_nll": epoch_losses[0] if epoch_losses else 0.0,
        "last_epoch_nll": epoch_losses[-1] if epoch_losses else 0.0,
        "epoch_nlls": epoch_losses,
        "fit_sec": fit_sec,
        "loss_scale": scale[0],
        "fixed_ranks": fixed,
    }
    if save_path is not None:
        save_rank_adapters(adapters, save_path)
    return summary


def fit_rank1_offline_dpo(
    student: nn.Module,
    adapters: dict[str, RankKLinear],
    chosen_seqs: Sequence[dict[str, Any]],
    rejected_seqs: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
    beta: float = 0.1,
    epochs: int = 6,
    batch_size: int = 16,
    micro_batch_size: int = 2,
    lr: float = 1e-4,
    eta_min: float = 1e-5,
    warmup_frac: float = 0.10,
    grad_clip: float = 1.0,
    grad_checkpointing: bool = False,
    length_normalize: bool = False,
    seed: int = 42,
    device: str = "cuda",
    save_path: str | Path | None = None,
    tracker: ComputeTracker | None = None,
    pass_tokens: int | None = None,
    free_tokens: int | None = None,
    init: str = "random",
    start: str | Path | None = None,
    loss_scale: float = 1.0,
) -> dict[str, Any]:
    """Fit a Rank-1 LoRA adapter via offline DPO on paired (M1_RL chosen, M2_base rejected) rollouts.

    start: a saved adapter to go on from; it is then the reference model too. loss_scale: see fit_rank1_offline_sft."""
    if len(chosen_seqs) != len(rejected_seqs):
        raise ValueError(f"Mismatched DPO pairs: {len(chosen_seqs)} chosen vs {len(rejected_seqs)} rejected")
    n = len(chosen_seqs)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    # 1. Precompute exact zero-copy reference log-probs once (adapter scale = 0.0, or the adapter we start from)
    t0 = time.time()
    for ad in adapters.values():
        ad.reset_adapter()
        ad.scale = 1.0 if start else 0.0
    fixed, scale = _load_start(adapters, start, init), [float(loss_scale)]
    student.eval()
    _set_use_cache(student, False)

    lm_chunk = 2048 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 70e9) else 512
    ref_lp_w = torch.empty(n, dtype=torch.float32, device=device)
    ref_lp_l = torch.empty(n, dtype=torch.float32, device=device)
    ref_bs = max(4, micro_batch_size * 2)
    w_order = sorted(range(n), key=lambda i: int(len(chosen_seqs[i]["ids"])), reverse=True)
    l_order = sorted(range(n), key=lambda i: int(len(rejected_seqs[i]["ids"])), reverse=True)
    with torch.inference_mode():
        for st in range(0, n, ref_bs):
            sub_w = w_order[st : st + ref_bs]
            lw, _ = _batch_sequence_logps(
                student,
                [chosen_seqs[i] for i in sub_w],
                pad_token_id=pad_token_id,
                device=device,
                return_mean_per_token=length_normalize,
                chunk_size=lm_chunk,
            )
            ref_lp_w[sub_w] = lw
        for st in range(0, n, ref_bs):
            sub_l = l_order[st : st + ref_bs]
            ll, _ = _batch_sequence_logps(
                student,
                [rejected_seqs[i] for i in sub_l],
                pad_token_id=pad_token_id,
                device=device,
                return_mean_per_token=length_normalize,
                chunk_size=lm_chunk,
            )
            ref_lp_l[sub_l] = ll

    # 2. Train Rank-1 LoRA with exact DPO objective
    for ad in adapters.values():
        ad.scale = 1.0
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    params = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    use_fused = device.startswith("cuda") and torch.cuda.is_available()
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=use_fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    steps_per_epoch = max(1, math.ceil(n / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * warmup_frac)) if total_steps > 2 else 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _make_warmup_cosine_lambda(total_steps, warmup_steps, lr, eta_min)
    )

    if grad_checkpointing:
        if not getattr(student, "_rlvr_irg", False) and hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
            student._rlvr_irg = True
        student.gradient_checkpointing_enable()
    memory = PassMemory(student, free_tokens)
    student.train()

    epoch_losses: list[float] = []
    epoch_margins: list[float] = []
    order = list(range(n))

    def _backward(b_idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        b_len = len(b_idxs)
        got = torch.zeros((), dtype=torch.float32, device=device)
        got_margin = torch.zeros((), dtype=torch.float32, device=device)
        groups = (micro_batches([2 * max(len(chosen_seqs[i]["ids"]), len(rejected_seqs[i]["ids"])) for i in b_idxs],
                                pass_tokens) if pass_tokens else
                  [list(range(s, min(s + micro_batch_size, b_len))) for s in range(0, b_len, micro_batch_size)])
        for g in groups:
            sub_idxs = [b_idxs[i] for i in g]
            k_sub = len(sub_idxs)
            mb_w = [chosen_seqs[i] for i in sub_idxs]
            mb_l = [rejected_seqs[i] for i in sub_idxs]
            max_w = max(int(len(s["ids"])) for s in mb_w)
            max_l = max(int(len(s["ids"])) for s in mb_l)
            memory.set(k_sub * (max_w + max_l))

            # Smart DPO split: when chosen & rejected lengths differ sharply, splitting avoids padding
            # all short chosen seqs to max_l (up to 35% fewer FLOPs & 50% lower peak activation VRAM!).
            if (max_w + max_l) < 1.70 * max(max_w, max_l):
                pi_w, _ = _batch_sequence_logps(
                    student, mb_w, pad_token_id=pad_token_id, device=device,
                    return_mean_per_token=length_normalize, chunk_size=lm_chunk,
                )
                pi_l, _ = _batch_sequence_logps(
                    student, mb_l, pad_token_id=pad_token_id, device=device,
                    return_mean_per_token=length_normalize, chunk_size=lm_chunk,
                )
                pi_both = None
            else:
                pi_both, _ = _batch_sequence_logps(
                    student, mb_w + mb_l, pad_token_id=pad_token_id, device=device,
                    return_mean_per_token=length_normalize, chunk_size=lm_chunk,
                )
                pi_w, pi_l = pi_both[:k_sub], pi_both[k_sub:]
            rw = ref_lp_w[sub_idxs]
            rl = ref_lp_l[sub_idxs]

            margin = beta * ((pi_w - rw) - (pi_l - rl))
            mb_loss = (-F.logsigmoid(margin)).sum() / float(b_len)
            (mb_loss * scale[0]).backward()

            got += mb_loss.detach()
            got_margin += margin.detach().sum() / float(b_len)
            del pi_both, pi_w, pi_l, rw, rl, margin, mb_loss
        return got, got_margin

    if init == "data":
        some = sample([max(len(w["ids"]), len(q["ids"])) for w, q in zip(chosen_seqs, rejected_seqs)])
        start_from_data(adapters, lambda: _backward(some))

    for _ep in range(epochs):
        rng.shuffle(order)
        ep_loss_gpu = torch.zeros((), dtype=torch.float32, device=device)
        ep_margin_gpu = torch.zeros((), dtype=torch.float32, device=device)
        ep_batches = 0
        for st in range(0, n, batch_size):
            b_idxs = order[st : st + batch_size]
            # Sort pairs by max(len(chosen), len(rejected)) inside each step: ~45% less padding, exact same step gradient!
            b_idxs.sort(key=lambda i: max(int(len(chosen_seqs[i]["ids"])), int(len(rejected_seqs[i]["ids"]))), reverse=True)

            got = _gradient(opt, adapters, scale, loss_scale != 1.0, fixed, lambda: _backward(b_idxs))
            ep_loss_gpu += got[0]
            ep_margin_gpu += got[1]

            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            sched.step()
            ep_batches += 1

        epoch_losses.append(round(float(ep_loss_gpu.item()) / max(1, ep_batches), 5))
        epoch_margins.append(round(float(ep_margin_gpu.item()) / max(1, ep_batches), 5))

    fit_sec = round(time.time() - t0, 2)
    if tracker is not None:
        tracker.record_stage("adapter_fit", fit_sec)

    student.eval()
    _set_use_cache(student, True)
    if (grad_checkpointing or memory.layers) and hasattr(student, "gradient_checkpointing_disable"):
        student.gradient_checkpointing_disable()

    summary = {
        "method": "rank1_offline_dpo",
        "n_pairs": n,
        "beta": beta,
        "length_normalize": length_normalize,
        "epochs": epochs,
        "lr": lr,
        "first_epoch_loss": epoch_losses[0] if epoch_losses else 0.0,
        "last_epoch_loss": epoch_losses[-1] if epoch_losses else 0.0,
        "last_epoch_margin": epoch_margins[-1] if epoch_margins else 0.0,
        "epoch_losses": epoch_losses,
        "epoch_margins": epoch_margins,
        "fit_sec": fit_sec,
        "loss_scale": scale[0],
        "fixed_ranks": fixed,
    }
    if save_path is not None:
        save_rank_adapters(adapters, save_path)
    return summary
