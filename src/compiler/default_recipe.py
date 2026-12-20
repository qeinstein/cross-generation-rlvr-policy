"""Locked zero-tuning ForkCompile-Default algorithm (Step 5).

Single unified recipe used identically across every model family, scale, and domain:
  1. Generate N=256 unlabeled prefixes B_1 from M2_base (zero verifiers, zero labels).
  2. Cache M2_base entropy/top-K and sequential teacher shifts Delta_RL = clip(log p1_RL - log p1_base, -3, 3).
  3. Structural fork localization: anchor bottom-80% routine tokens strictly to M2_base, shift top-20%
     high-entropy forks by Delta_RL, and fit a pure Rank-1 (r=1, alpha=1.0) adapter with muP+KL_0-calibrated
     AdamW (10% linear warmup, cosine decay to 1e-5, best-epoch KL guard).
  4. Automatic 1R vs 2R proximal check from Step-0 median(|Delta_RL|_fork):
       - If >= tau_delta (0.25): return Round-1 Rank-1 adapter.
       - If <  tau_delta (0.25): run 1 proximal Moving-Anchor refinement round on B_2 = B_1 U P_2
         (P_2 ~ pi_1), anchoring routine-80% to pi_1 and top-20% forks to the exact fixed-point
         target softmax(log p2_base + Delta_RL), warm-starting the SAME Rank-1 adapter (never Rank-2).
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.gpu_profile import can_keep_student_on_gpu_during_teacher, recommend_compile_limits
from src.eval_harness.model_loader import (
    AdapterSpec,
    MergedModelContext,
    export_adapters_as_peft_dir,
    should_prefer_merged_vllm,
)
from .offline_compiler import (
    cache_m2_topk_batched,
    cache_student_at_topidx_batched,
    cache_teacher_at_topidx_batched,
    fit_rank_adapter_kl,
    generate_unlabeled_prefixes_vllm,
    generate_unlabeled_prefixes_vllm_grouped,
    load_text_causal_lm,
    load_unlabeled_code_calibration_prompts,
    load_unlabeled_math_calibration_prompts,
)
from .rank_adapter import RankKLinear, attach_rank_adapters, load_rank_adapters, save_rank_adapters
from .targets import build_target_probs, build_token_mask, compute_shift_diagnostics


def prefix_stop_strings(domain: str, prompt_mode: str) -> tuple[str, ...]:
    """Stop strings for unlabeled prefix generation, matched to the prompt format.

    Base-format code prompts end inside an open ```python fence, so the first ``` the model emits is the
    closing fence. Chat (instruct) responses OPEN with ```python, so a ``` stop would end every response
    at its first token; there the chat model's own end-of-turn terminates generation (same convention
    as the evaluation harness, which uses no fence stop in instruct mode).
    """
    if domain.lower() == "code":
        return () if prompt_mode == "instruct" else ("\n```", "```", "\n\nTask:", "\nTask:")
    return ("\n\nProblem:", "\nProblem:")  # math: unchanged


@dataclass(frozen=True)
class ForkCompileDefaultConfig:
    """Frozen hyperparameter specification for ForkCompile-Default (never tuned per model)."""

    fork_frac: float = 0.20
    tau_delta: float = 0.25
    rank: int = 1
    alpha: float = 1.0
    n_prefixes_r1: int = 256
    n_prefixes_r2: int = 256
    top_k: int = 32
    max_new_tokens: int = 640
    epochs_r1: int = 6
    epochs_r2: int = 4
    batch_size: int = 16
    clip_val: float = 3.0
    base_lr: float = 1e-3
    eta_min: float = 1e-5
    warmup_frac: float = 0.10
    grad_clip: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = ForkCompileDefaultConfig()


def should_run_round2(shift_diagnostics: dict[str, Any], *, tau_delta: float = DEFAULT_CONFIG.tau_delta) -> bool:
    """Deterministic zero-label Round-2 trigger from Step-0 median(|Delta_RL|) on top-20% forks."""
    med = float(shift_diagnostics["median_abs_delta_rl_forks"])
    return med < float(tau_delta)


def build_round2_proximal_targets(
    seqs: Sequence[dict[str, Any]],
    *,
    fork_frac: float = DEFAULT_CONFIG.fork_frac,
    clip_val: float = DEFAULT_CONFIG.clip_val,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Build exact fixed-point Round-2 Moving-Anchor targets over B_2 = B_1 U P_2.

    Every sequence dict in `seqs` must contain:
      - "ent_pi1":    (T,) full-vocab entropy of Round-1 policy pi_1
      - "lp_pi1":     (T, K) log-probs of pi_1 at `top_idx`
      - "lp_m2":      (T, K) log-probs of frozen M2_base at `top_idx`
      - "lp_m1_base": (T, K) log-probs of M1_base at `top_idx`
      - "lp_m1_rl":   (T, K) log-probs of M1_RL at `top_idx`

    Fork tokens (top `fork_frac` under H(pi_1)) target softmax(lp_m2 + Delta_RL) — an exact fixed
    point that never double-counts Round 1. Routine tokens anchor to pi_1, releasing 4:1 Round-1
    routine damping while preserving routine stability.
    """
    all_ent = torch.cat([s["ent_pi1"].float() for s in seqs], dim=0)
    flat_mask, tau = build_token_mask(all_ent, mask_mode="fork", fork_frac=fork_frac)

    targets: list[torch.Tensor] = []
    offset = 0
    active_tokens = 0
    total_tokens = int(all_ent.numel())

    for s in seqs:
        t_len = int(s["ent_pi1"].shape[0])
        m = flat_mask[offset : offset + t_len]
        offset += t_len
        active_tokens += int(m.sum().item())

        lp_m2 = s["lp_m2"].float()
        lp_pi1 = s["lp_pi1"].float()
        d_rl = torch.clamp(s["lp_m1_rl"].float() - s["lp_m1_base"].float(), -clip_val, clip_val)

        p_fork_star = F.softmax(lp_m2 + d_rl, dim=-1)
        p_pi1 = F.softmax(lp_pi1, dim=-1)
        p_tgt = torch.where(m.unsqueeze(-1), p_fork_star, p_pi1)
        targets.append(p_tgt)

    stats = {
        "total_tokens": total_tokens,
        "active_tokens": active_tokens,
        "active_frac": round(active_tokens / max(1, total_tokens), 6),
        "fork_tau_pi1": round(tau, 6),
    }
    return targets, stats


def fit_fork_default_from_cached(
    student: nn.Module,
    adapters: dict[str, RankKLinear],
    seqs_r1: Sequence[dict[str, Any]],
    *,
    shared_vocab: int,
    pad_token_id: int = 0,
    config: ForkCompileDefaultConfig = DEFAULT_CONFIG,
    micro_batch_size: int = 16,
    grad_checkpointing: bool = False,
    seed: int = 42,
    device: str = "cuda",
    save_path: str | Path | None = None,
    tracker: ComputeTracker | None = None,
    seqs_r2_extra: Sequence[dict[str, Any]] | None = None,
    force_round2: bool | None = None,
) -> dict[str, Any]:
    """Run Round 1 (and optionally Round 2 when `seqs_r2_extra` is provided) on pre-cached buffers.

    Useful both as the pure-PyTorch core inside `compile_fork_default` and for fast CPU unit tests.
    """
    diag = compute_shift_diagnostics(seqs_r1, fork_frac=config.fork_frac, clip_val=config.clip_val)
    auto_r2 = should_run_round2(diag, tau_delta=config.tau_delta)
    run_r2 = auto_r2 if force_round2 is None else bool(force_round2)

    targets_r1, stats_r1 = build_target_probs(
        seqs_r1,
        shift_mode="raw_rl",
        mask_mode="fork",
        fork_frac=config.fork_frac,
        clip_val=config.clip_val,
        seed=seed,
    )
    fit_r1 = fit_rank_adapter_kl(
        student,
        adapters,
        seqs_r1,
        targets_r1,
        shared_vocab=shared_vocab,
        pad_token_id=pad_token_id,
        epochs=config.epochs_r1,
        batch_size=config.batch_size,
        micro_batch_size=micro_batch_size,
        lr=config.base_lr,
        eta_min=config.eta_min,
        grad_clip=config.grad_clip,
        grad_checkpointing=grad_checkpointing,
        seed=seed,
        device=device,
        save_path=save_path if not (run_r2 and seqs_r2_extra is not None) else None,
        tracker=tracker,
        warm_start=False,
        auto_lr=True,
        ref_key="lp_m2",
        warmup_frac=config.warmup_frac,
        restore_best_epoch=True,
        stage_name="adapter_fit",
    )

    out: dict[str, Any] = {
        "config": config.to_dict(),
        "shift_diagnostics": diag,
        "auto_triggered_round2": auto_r2,
        "rounds_executed": 1,
        "round1": {"mask_stats": stats_r1, "fit": fit_r1},
    }

    if run_r2 and seqs_r2_extra is not None:
        b2 = list(seqs_r1) + list(seqs_r2_extra)
        # Ensure pi_1 log-probs/entropies are cached on B_2 using the fitted Round-1 adapter in-place
        for ad in adapters.values():
            ad.scale = config.alpha
        if not all("lp_pi1" in s and "ent_pi1" in s for s in b2):
            cache_student_at_topidx_batched(
                student,
                b2,
                lp_key="lp_pi1",
                ent_key="ent_pi1",
                shared_vocab=shared_vocab,
                pad_token_id=pad_token_id,
                batch_size=max(4, micro_batch_size),
                device=device,
            )
        targets_r2, stats_r2 = build_round2_proximal_targets(
            b2, fork_frac=config.fork_frac, clip_val=config.clip_val
        )
        fit_r2 = fit_rank_adapter_kl(
            student,
            adapters,
            b2,
            targets_r2,
            shared_vocab=shared_vocab,
            pad_token_id=pad_token_id,
            epochs=config.epochs_r2,
            batch_size=config.batch_size,
            micro_batch_size=micro_batch_size,
            lr=config.base_lr,
            eta_min=config.eta_min,
            grad_clip=config.grad_clip,
            grad_checkpointing=grad_checkpointing,
            seed=seed + 1000,
            device=device,
            save_path=save_path,
            tracker=tracker,
            warm_start=True,
            auto_lr=True,
            ref_key="lp_pi1",
            warmup_frac=config.warmup_frac,
            restore_best_epoch=True,
            stage_name="adapter_fit",
        )
        out["rounds_executed"] = 2
        out["round2"] = {"mask_stats": stats_r2, "fit": fit_r2}

    return out


def compile_fork_default(
    *,
    m1_base: str,
    m1_rl: str,
    m2_base: str,
    save_path: str | Path,
    scale: str = "",
    seed: int = 42,
    config: ForkCompileDefaultConfig = DEFAULT_CONFIG,
    domain: str = "math",
    m1_revision: str | None = None,
    m2_revision: str | None = None,
    m1_rl_adapter_path: str | Path | None = None,
    prompts_r1: Sequence[str] | None = None,
    prompts_r2: Sequence[str] | None = None,
    prompt_mode: str = "base",
    cache_r1_path: str | Path | None = None,
    cache_r2_path: str | Path | None = None,
    micro_batch_size: int = 16,
    cache_batch_size: int = 24,
    grad_checkpointing: bool = False,
    device: str = "cuda",
    ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end zero-tuning ForkCompile-Default compiler with full ComputeTracker logging."""
    from transformers import AutoTokenizer

    tracker = ComputeTracker(
        run_id=f"fork_default_{scale.lower() or 'run'}_s{seed}",
        scale=scale,
        method="fork_compile_default",
    )

    tok_m1_kw: dict[str, Any] = {"trust_remote_code": True}
    if m1_revision is not None:
        tok_m1_kw["revision"] = m1_revision
    tok_m2_kw: dict[str, Any] = {"trust_remote_code": True}
    if m2_revision is not None:
        tok_m2_kw["revision"] = m2_revision
    tok_m1 = AutoTokenizer.from_pretrained(m1_base, **tok_m1_kw)
    tok_m2 = AutoTokenizer.from_pretrained(m2_base, **tok_m2_kw)
    raw_eos_m2 = tok_m2.eos_token_id
    eos_m2_scalar = int(raw_eos_m2[0]) if isinstance(raw_eos_m2, (list, tuple)) else (int(raw_eos_m2) if raw_eos_m2 is not None else 0)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = eos_m2_scalar
    shared_vocab = min(len(tok_m1), len(tok_m2))

    lim = recommend_compile_limits(
        m1_base,
        m2_base,
        requested_micro_bs=micro_batch_size,
        requested_cache_bs=cache_batch_size,
        requested_grad_ckpt=grad_checkpointing,
    )
    vllm_max_num_seqs = int(lim["vllm_max_num_seqs"])
    eff_cache_bs_m2 = int(lim["cache_bs_m2"])
    eff_cache_bs_m1 = int(lim["cache_bs_m1"])
    eff_softmax_chunk = int(lim["softmax_chunk"])
    eff_grad_ckpt = bool(lim["grad_ckpt"])
    eff_micro_bs = int(lim["micro_bs"])
    gen_stop = prefix_stop_strings(domain, prompt_mode)

    # Load or build calibration prompt pool (R1 = first 256, R2 = next 256, strictly disjoint)
    if prompts_r1 is None or prompts_r2 is None:
        loader_fn = (
            load_unlabeled_code_calibration_prompts
            if domain.lower() == "code"
            else load_unlabeled_math_calibration_prompts
        )
        all_prompts = loader_fn(
            config.n_prefixes_r1 + config.n_prefixes_r2,
            seed=seed,
            prompt_mode=prompt_mode,
            tokenizer=tok_m2,
        )
        if prompts_r1 is None:
            prompts_r1 = all_prompts[: config.n_prefixes_r1]
        if prompts_r2 is None:
            prompts_r2 = all_prompts[config.n_prefixes_r1 : config.n_prefixes_r1 + config.n_prefixes_r2]

    # Round 1: load or generate & cache B_1
    r1_cached_file = Path(cache_r1_path) if cache_r1_path else None
    m2_cpu = None
    if r1_cached_file is not None and r1_cached_file.exists():
        obj = torch.load(r1_cached_file, map_location="cpu", weights_only=False)
        seqs_r1 = obj["seqs"]
        prior_t = obj.get("timing", {})
        if prior_t:
            tracker.load_prior_compute(
                {
                    "total_wall_sec": float(prior_t.get("prefix_gen_sec", 0.0))
                    + float(prior_t.get("logit_cache_sec", 0.0)),
                    "stages_sec": {
                        "prefix_gen": float(prior_t.get("prefix_gen_sec", 0.0)),
                        "logit_cache": float(prior_t.get("logit_cache_sec", 0.0)),
                    },
                    "stage_calls": {"prefix_gen": 1, "logit_cache": 1},
                }
            )
    else:
        with tracker.stage("prefix_gen"):
            seqs_r1 = generate_unlabeled_prefixes_vllm(
                m2_base,
                prompts_r1,
                revision=m2_revision,
                seed=seed,
                max_new_tokens=config.max_new_tokens,
                stop=gen_stop,
                max_num_seqs=vllm_max_num_seqs,
            )
        with tracker.stage("logit_cache"):
            m2_mdl = load_text_causal_lm(
                m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16, attn_implementation="auto"
            )
            cache_m2_topk_batched(
                m2_mdl,
                seqs_r1,
                shared_vocab=shared_vocab,
                top_k=config.top_k,
                pad_token_id=tok_m2.pad_token_id,
                batch_size=eff_cache_bs_m2,
                softmax_chunk=eff_softmax_chunk,
                device=device,
            )
            keep_m2_vram = can_keep_student_on_gpu_during_teacher(m1_base, m2_base)
            if keep_m2_vram:
                m2_cpu = m2_mdl  # Stays resident in GPU VRAM (skips 16-18GB GPU->CPU->GPU PCIe copies!)
            else:
                m2_cpu = m2_mdl.to("cpu")
                del m2_mdl
                gc.collect()
                torch.cuda.empty_cache()

            cache_teacher_at_topidx_batched(
                m1_base,
                seqs_r1,
                key="lp_m1_base",
                shared_vocab=shared_vocab,
                eos_token_id=tok_m2.eos_token_id,
                pad_token_id=tok_m2.pad_token_id,
                revision=m1_revision,
                batch_size=eff_cache_bs_m1,
                softmax_chunk=eff_softmax_chunk,
                device=device,
            )
            cache_teacher_at_topidx_batched(
                m1_rl,
                seqs_r1,
                key="lp_m1_rl",
                shared_vocab=shared_vocab,
                eos_token_id=tok_m2.eos_token_id,
                pad_token_id=tok_m2.pad_token_id,
                revision=m1_revision if m1_rl_adapter_path is not None else None,
                adapter_path=m1_rl_adapter_path,
                batch_size=eff_cache_bs_m1,
                softmax_chunk=eff_softmax_chunk,
                device=device,
            )
        if r1_cached_file is not None:
            r1_cached_file.parent.mkdir(parents=True, exist_ok=True)
            s_now = tracker.summary()
            torch.save(
                {
                    "seqs": seqs_r1,
                    "timing": {
                        "prefix_gen_sec": s_now["prefix_gen_sec"],
                        "logit_cache_sec": s_now["logit_cache_sec"],
                    },
                },
                r1_cached_file,
            )

    # Step-0 shift diagnostic & automatic Round-2 decision (zero labels)
    diag = compute_shift_diagnostics(seqs_r1, fork_frac=config.fork_frac, clip_val=config.clip_val)
    run_r2 = should_run_round2(diag, tau_delta=config.tau_delta)

    # Load M2_base once, attach Rank-1 adapters, and fit Round 1
    if m2_cpu is not None:
        student = m2_cpu.to(device)
        m2_cpu = None
    else:
        student = load_text_causal_lm(
            m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16, attn_implementation="auto"
        )
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=config.rank)

    targets_r1, stats_r1 = build_target_probs(
        seqs_r1,
        shift_mode="raw_rl",
        mask_mode="fork",
        fork_frac=config.fork_frac,
        clip_val=config.clip_val,
        seed=seed,
    )
    r1_save = save_path if not run_r2 else None
    fit_r1 = fit_rank_adapter_kl(
        student,
        adapters,
        seqs_r1,
        targets_r1,
        shared_vocab=shared_vocab,
        pad_token_id=tok_m2.pad_token_id,
        epochs=config.epochs_r1,
        batch_size=config.batch_size,
        micro_batch_size=eff_micro_bs,
        lr=config.base_lr,
        eta_min=config.eta_min,
        grad_clip=config.grad_clip,
        grad_checkpointing=eff_grad_ckpt,
        seed=seed,
        device=device,
        alpha=config.alpha,
        save_path=r1_save,
        tracker=tracker,
        warm_start=False,
        auto_lr=True,
        ref_key="lp_m2",
        warmup_frac=config.warmup_frac,
        restore_best_epoch=True,
        stage_name="adapter_fit",
    )

    result: dict[str, Any] = {
        "config": config.to_dict(),
        "shared_vocab": shared_vocab,
        "shift_diagnostics": diag,
        "auto_triggered_round2": run_r2,
        "rounds_executed": 1,
        "round1": {"mask_stats": stats_r1, "fit": fit_r1},
    }

    if run_r2:
        # Save Round-1 adapter temporarily on disk and offload student during vLLM + teacher scoring
        r1_tmp_dir = Path(tempfile.mkdtemp(prefix="fork_r1_"))
        r1_tmp_pt = r1_tmp_dir / "r1_adapter.pt"
        save_rank_adapters(adapters, r1_tmp_pt)
        r1_peft_dir, _ = export_adapters_as_peft_dir(
            [AdapterSpec(path=str(r1_tmp_pt), scale=config.alpha)],
            r1_tmp_dir / "peft",
        )

        student.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        # Generate P_2 ~ pi_1 via fast vLLM LoRA hot-swap (no 8GB disk merge needed)
        r2_cached_file = Path(cache_r2_path) if cache_r2_path else None
        try:
            if r2_cached_file is not None and r2_cached_file.exists():
                obj_r2 = torch.load(r2_cached_file, map_location="cpu", weights_only=False)
                seqs_r2 = obj_r2["seqs"]
                pt2 = obj_r2.get("timing", {})
                if pt2.get("prefix_gen_sec", 0.0) > 0:
                    tracker.record_stage("prefix_gen", float(pt2["prefix_gen_sec"]))
                if pt2.get("logit_cache_sec", 0.0) > 0:
                    tracker.record_stage("logit_cache", float(pt2["logit_cache_sec"]))
            else:
                r2_pg0 = float(tracker.stage_seconds.get("prefix_gen", 0.0))
                r2_lc0 = float(tracker.stage_seconds.get("logit_cache", 0.0))
                with tracker.stage("prefix_gen"):
                    if should_prefer_merged_vllm(m2_base):
                        with MergedModelContext(
                            m2_base, [AdapterSpec(path=str(r1_tmp_pt), scale=config.alpha)], revision=m2_revision
                        ) as merged_dir:
                            seqs_r2 = generate_unlabeled_prefixes_vllm(
                                merged_dir,
                                prompts_r2,
                                seed=seed + 1000,
                                max_new_tokens=config.max_new_tokens,
                                stop=gen_stop,
                                max_num_seqs=vllm_max_num_seqs,
                            )
                    else:
                        try:
                            seqs_r2 = generate_unlabeled_prefixes_vllm(
                                m2_base,
                                prompts_r2,
                                revision=m2_revision,
                                seed=seed + 1000,
                                max_new_tokens=config.max_new_tokens,
                                stop=gen_stop,
                                lora_path=r1_peft_dir,
                                max_lora_rank=max(8, config.rank),
                                max_num_seqs=vllm_max_num_seqs,
                            )
                        except Exception:
                            with MergedModelContext(
                                m2_base, [AdapterSpec(path=str(r1_tmp_pt), scale=config.alpha)], revision=m2_revision
                            ) as merged_dir:
                                seqs_r2 = generate_unlabeled_prefixes_vllm(
                                    merged_dir,
                                    prompts_r2,
                                    seed=seed + 1000,
                                    max_new_tokens=config.max_new_tokens,
                                    stop=gen_stop,
                                    max_num_seqs=vllm_max_num_seqs,
                                )
                # Bring student back to GPU to cache frozen M2_base (scale=0.0) on P_2 and pi_1 (scale=1.0) on B_2
                student.to(device)
                with tracker.stage("logit_cache"):
                    for ad in adapters.values():
                        ad.scale = 0.0
                    cache_m2_topk_batched(
                        student,
                        seqs_r2,
                        shared_vocab=shared_vocab,
                        top_k=config.top_k,
                        pad_token_id=tok_m2.pad_token_id,
                        batch_size=eff_cache_bs_m2,
                        softmax_chunk=eff_softmax_chunk,
                        device=device,
                    )
                    for ad in adapters.values():
                        ad.scale = config.alpha
                    b2 = list(seqs_r1) + list(seqs_r2)
                    cache_student_at_topidx_batched(
                        student,
                        b2,
                        lp_key="lp_pi1",
                        ent_key="ent_pi1",
                        shared_vocab=shared_vocab,
                        pad_token_id=tok_m2.pad_token_id,
                        batch_size=eff_cache_bs_m2,
                        softmax_chunk=eff_softmax_chunk,
                        device=device,
                    )
                    if not can_keep_student_on_gpu_during_teacher(m1_base, m2_base):
                        student.to("cpu")
                        gc.collect()
                        torch.cuda.empty_cache()

                    cache_teacher_at_topidx_batched(
                        m1_base,
                        seqs_r2,
                        key="lp_m1_base",
                        shared_vocab=shared_vocab,
                        eos_token_id=eos_m2_scalar,
                        pad_token_id=tok_m2.pad_token_id,
                        revision=m1_revision,
                        batch_size=eff_cache_bs_m1,
                        softmax_chunk=eff_softmax_chunk,
                        device=device,
                    )
                    cache_teacher_at_topidx_batched(
                        m1_rl,
                        seqs_r2,
                        key="lp_m1_rl",
                        shared_vocab=shared_vocab,
                        eos_token_id=eos_m2_scalar,
                        pad_token_id=tok_m2.pad_token_id,
                        revision=m1_revision if m1_rl_adapter_path is not None else None,
                        adapter_path=m1_rl_adapter_path,
                        batch_size=eff_cache_bs_m1,
                        softmax_chunk=eff_softmax_chunk,
                        device=device,
                    )
                if r2_cached_file is not None:
                    r2_cached_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_r2 = r2_cached_file.with_name(f".{r2_cached_file.name}.{os.getpid()}.tmp")
                    torch.save(
                        {
                            "seqs": seqs_r2,
                            "timing": {
                                "prefix_gen_sec": max(0.0, float(tracker.stage_seconds.get("prefix_gen", 0.0)) - r2_pg0),
                                "logit_cache_sec": max(0.0, float(tracker.stage_seconds.get("logit_cache", 0.0)) - r2_lc0),
                            },
                        },
                        tmp_r2,
                    )
                    os.replace(tmp_r2, r2_cached_file)
        finally:
            shutil.rmtree(r1_tmp_dir, ignore_errors=True)
            shutil.rmtree(r1_peft_dir, ignore_errors=True)

        # Bring student back to GPU (still holding Round-1 Rank-1 weights) and warm-start Round 2
        student.to(device)
        b2 = list(seqs_r1) + list(seqs_r2)
        if not all("lp_pi1" in s and "ent_pi1" in s for s in b2):
            with tracker.stage("logit_cache"):
                for ad in adapters.values():
                    ad.scale = config.alpha
                cache_student_at_topidx_batched(
                    student,
                    b2,
                    lp_key="lp_pi1",
                    ent_key="ent_pi1",
                    shared_vocab=shared_vocab,
                    pad_token_id=tok_m2.pad_token_id,
                    batch_size=eff_cache_bs_m2,
                    softmax_chunk=eff_softmax_chunk,
                    device=device,
                )

        targets_r2, stats_r2 = build_round2_proximal_targets(
            b2, fork_frac=config.fork_frac, clip_val=config.clip_val
        )
        fit_r2 = fit_rank_adapter_kl(
            student,
            adapters,
            b2,
            targets_r2,
            shared_vocab=shared_vocab,
            pad_token_id=tok_m2.pad_token_id,
            epochs=config.epochs_r2,
            batch_size=config.batch_size,
            micro_batch_size=eff_micro_bs,
            lr=config.base_lr,
            eta_min=config.eta_min,
            grad_clip=config.grad_clip,
            grad_checkpointing=eff_grad_ckpt,
            seed=seed + 1000,
            device=device,
            alpha=config.alpha,
            save_path=save_path,
            tracker=tracker,
            warm_start=True,
            auto_lr=True,
            ref_key="lp_pi1",
            warmup_frac=config.warmup_frac,
            restore_best_epoch=True,
            stage_name="adapter_fit",
        )
        result["rounds_executed"] = 2
        result["round2"] = {"mask_stats": stats_r2, "fit": fit_r2}

    del student
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result["compute"] = tracker.summary()
    if ledger_path is not None:
        tracker.append_ledger(ledger_path)
    return result


def _multiseed_r1_stage(
    *,
    m1_base: str,
    m1_rl: str,
    m2_base: str,
    seed_specs: Sequence[dict[str, Any]],
    scale: str,
    config: ForkCompileDefaultConfig,
    domain: str,
    m1_revision: str | None,
    m2_revision: str | None,
    m1_rl_adapter_path: str | Path | None,
    prompt_mode: str,
    micro_batch_size: int,
    cache_batch_size: int,
    grad_checkpointing: bool,
    device: str,
    method: str = "fork_compile_default",
    run_id_prefix: str = "fork_default",
) -> dict[str, Any]:
    """Stage 1 of multi-seed ForkCompile-Default: tokenizers, limits, prompt pools, and the Round-1 prefix +
    logit caches (loaded from `cache_r1_path` when present, else generated and saved there). Shared verbatim
    by the locked recipe and by the AllTok-raw comparison arm so both see identically built caches."""
    from transformers import AutoTokenizer

    tok_m1_kw: dict[str, Any] = {"trust_remote_code": True}
    if m1_revision is not None:
        tok_m1_kw["revision"] = m1_revision
    tok_m2_kw: dict[str, Any] = {"trust_remote_code": True}
    if m2_revision is not None:
        tok_m2_kw["revision"] = m2_revision
    tok_m1 = AutoTokenizer.from_pretrained(m1_base, **tok_m1_kw)
    tok_m2 = AutoTokenizer.from_pretrained(m2_base, **tok_m2_kw)
    raw_eos_m2 = tok_m2.eos_token_id
    eos_m2_scalar = int(raw_eos_m2[0]) if isinstance(raw_eos_m2, (list, tuple)) else (int(raw_eos_m2) if raw_eos_m2 is not None else 0)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = eos_m2_scalar
    shared_vocab = min(len(tok_m1), len(tok_m2))

    lim = recommend_compile_limits(
        m1_base,
        m2_base,
        requested_micro_bs=micro_batch_size,
        requested_cache_bs=cache_batch_size,
        requested_grad_ckpt=grad_checkpointing,
    )
    vllm_max_num_seqs = int(lim["vllm_max_num_seqs"])
    eff_cache_bs_m2 = int(lim["cache_bs_m2"])
    eff_cache_bs_m1 = int(lim["cache_bs_m1"])
    eff_softmax_chunk = int(lim["softmax_chunk"])
    eff_grad_ckpt = bool(lim["grad_ckpt"])
    eff_micro_bs = int(lim["micro_bs"])
    gen_stop = prefix_stop_strings(domain, prompt_mode)

    loader_fn = (
        load_unlabeled_code_calibration_prompts
        if domain.lower() == "code"
        else load_unlabeled_math_calibration_prompts
    )

    seeds = [int(sp["seed"]) for sp in seed_specs]
    spec_by_seed = {int(sp["seed"]): sp for sp in seed_specs}
    trackers = {
        s: ComputeTracker(
            run_id=f"{run_id_prefix}_{scale.lower() or 'run'}_s{s}",
            scale=scale,
            method=method,
            n_gpus=1,
        )
        for s in seeds
    }

    prompts_r1_by_seed: dict[int, list[str]] = {}
    prompts_r2_by_seed: dict[int, list[str]] = {}
    for s in seeds:
        all_p = loader_fn(
            config.n_prefixes_r1 + config.n_prefixes_r2,
            seed=s,
            prompt_mode=prompt_mode,
            tokenizer=tok_m2,
        )
        prompts_r1_by_seed[s] = all_p[: config.n_prefixes_r1]
        prompts_r2_by_seed[s] = all_p[config.n_prefixes_r1 : config.n_prefixes_r1 + config.n_prefixes_r2]

    # Stage 1: Round-1 prefix gen & teacher caching batched across all uncached seeds (1 vLLM boot, 1 M1_base, 1 M1_rl!)
    seqs_r1_by_seed: dict[int, list[dict[str, Any]]] = {}
    uncached_r1_seeds: list[int] = []
    for s in seeds:
        cpath = spec_by_seed[s].get("cache_r1_path")
        cfile = Path(cpath) if cpath else None
        if cfile is not None and cfile.exists():
            obj = torch.load(cfile, map_location="cpu", weights_only=False)
            seqs_r1_by_seed[s] = obj["seqs"]
            pt = obj.get("timing", {})
            if pt:
                trackers[s].load_prior_compute(
                    {
                        "total_wall_sec": float(pt.get("prefix_gen_sec", 0.0)) + float(pt.get("logit_cache_sec", 0.0)),
                        "stages_sec": {
                            "prefix_gen": float(pt.get("prefix_gen_sec", 0.0)),
                            "logit_cache": float(pt.get("logit_cache_sec", 0.0)),
                        },
                        "stage_calls": {"prefix_gen": 1, "logit_cache": 1},
                    }
                )
        else:
            uncached_r1_seeds.append(s)

    m2_cpu = None
    if uncached_r1_seeds:
        t0 = time.perf_counter()
        grouped_r1 = generate_unlabeled_prefixes_vllm_grouped(
            m2_base,
            [{"prompts": prompts_r1_by_seed[s], "seed": s} for s in uncached_r1_seeds],
            revision=m2_revision,
            max_new_tokens=config.max_new_tokens,
            stop=gen_stop,
            max_num_seqs=vllm_max_num_seqs,
        )
        r1_gen_sec = (time.perf_counter() - t0) / len(uncached_r1_seeds)
        for s, seqs in zip(uncached_r1_seeds, grouped_r1):
            seqs_r1_by_seed[s] = seqs
            trackers[s].record_stage("prefix_gen", r1_gen_sec)

        t1 = time.perf_counter()
        flat_r1 = [seq for s in uncached_r1_seeds for seq in seqs_r1_by_seed[s]]
        m2_mdl = load_text_causal_lm(
            m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16, attn_implementation="auto"
        )
        cache_m2_topk_batched(
            m2_mdl,
            flat_r1,
            shared_vocab=shared_vocab,
            top_k=config.top_k,
            pad_token_id=tok_m2.pad_token_id,
            batch_size=eff_cache_bs_m2,
            softmax_chunk=eff_softmax_chunk,
            device=device,
        )
        keep_m2_vram = can_keep_student_on_gpu_during_teacher(m1_base, m2_base)
        if keep_m2_vram:
            m2_cpu = m2_mdl
        else:
            m2_cpu = m2_mdl.to("cpu")
            del m2_mdl
            gc.collect()
            torch.cuda.empty_cache()

        cache_teacher_at_topidx_batched(
            m1_base,
            flat_r1,
            key="lp_m1_base",
            shared_vocab=shared_vocab,
            eos_token_id=eos_m2_scalar,
            pad_token_id=tok_m2.pad_token_id,
            revision=m1_revision,
            batch_size=eff_cache_bs_m1,
            softmax_chunk=eff_softmax_chunk,
            device=device,
        )
        cache_teacher_at_topidx_batched(
            m1_rl,
            flat_r1,
            key="lp_m1_rl",
            shared_vocab=shared_vocab,
            eos_token_id=eos_m2_scalar,
            pad_token_id=tok_m2.pad_token_id,
            revision=m1_revision if m1_rl_adapter_path is not None else None,
            adapter_path=m1_rl_adapter_path,
            batch_size=eff_cache_bs_m1,
            softmax_chunk=eff_softmax_chunk,
            device=device,
        )
        r1_cache_sec = (time.perf_counter() - t1) / len(uncached_r1_seeds)
        for s in uncached_r1_seeds:
            trackers[s].record_stage("logit_cache", r1_cache_sec)
            cpath = spec_by_seed[s].get("cache_r1_path")
            if cpath:
                cf = Path(cpath)
                cf.parent.mkdir(parents=True, exist_ok=True)
                s_now = trackers[s].summary()
                tmp_cf = cf.with_name(f".{cf.name}.{os.getpid()}.tmp")
                try:
                    torch.save(
                        {
                            "seqs": seqs_r1_by_seed[s],
                            "timing": {
                                "prefix_gen_sec": s_now["prefix_gen_sec"],
                                "logit_cache_sec": s_now["logit_cache_sec"],
                            },
                        },
                        tmp_cf,
                    )
                    os.replace(tmp_cf, cf)
                except BaseException:
                    tmp_cf.unlink(missing_ok=True)
                    raise

    return {
        "tok_m2": tok_m2, "shared_vocab": shared_vocab, "seeds": seeds, "spec_by_seed": spec_by_seed,
        "trackers": trackers, "prompts_r2_by_seed": prompts_r2_by_seed, "seqs_r1_by_seed": seqs_r1_by_seed,
        "m2_cpu": m2_cpu, "gen_stop": gen_stop, "vllm_max_num_seqs": vllm_max_num_seqs,
        "eff_cache_bs_m2": eff_cache_bs_m2, "eff_cache_bs_m1": eff_cache_bs_m1,
        "eff_softmax_chunk": eff_softmax_chunk, "eff_grad_ckpt": eff_grad_ckpt, "eff_micro_bs": eff_micro_bs,
    }


def compile_fork_default_multiseed(
    *,
    m1_base: str,
    m1_rl: str,
    m2_base: str,
    seed_specs: Sequence[dict[str, Any]],
    scale: str = "",
    config: ForkCompileDefaultConfig = DEFAULT_CONFIG,
    domain: str = "math",
    m1_revision: str | None = None,
    m2_revision: str | None = None,
    m1_rl_adapter_path: str | Path | None = None,
    prompt_mode: str = "base",
    micro_batch_size: int = 16,
    cache_batch_size: int = 24,
    grad_checkpointing: bool = False,
    device: str = "cuda",
    ledger_path: str | Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Multi-seed batched ForkCompile-Default (2.5-3.5x faster, bit-for-bit identical per-seed math).

    Each item in `seed_specs` is a dict with:
      - "seed": int
      - "save_path": Path | str
      - "cache_r1_path": Path | str | None
      - "cache_r2_path": Path | str | None
    Amortizes expensive 7B-14B model loads (6 total instead of 18 across 3 seeds) and vLLM engine
    startups (2 total instead of 6) while keeping every seed's prompt pool, sampling seed, targets,
    and Rank-1 adapter optimization strictly independent.
    """
    if len(seed_specs) <= 1:
        if not seed_specs:
            return {}
        sp = seed_specs[0]
        res = compile_fork_default(
            m1_base=m1_base,
            m1_rl=m1_rl,
            m2_base=m2_base,
            save_path=sp["save_path"],
            scale=scale,
            seed=int(sp["seed"]),
            config=config,
            domain=domain,
            m1_revision=m1_revision,
            m2_revision=m2_revision,
            m1_rl_adapter_path=m1_rl_adapter_path,
            prompt_mode=prompt_mode,
            cache_r1_path=sp.get("cache_r1_path"),
            cache_r2_path=sp.get("cache_r2_path"),
            micro_batch_size=micro_batch_size,
            cache_batch_size=cache_batch_size,
            grad_checkpointing=grad_checkpointing,
            device=device,
            ledger_path=ledger_path,
        )
        return {int(sp["seed"]): res}

    st = _multiseed_r1_stage(
        m1_base=m1_base, m1_rl=m1_rl, m2_base=m2_base, seed_specs=seed_specs, scale=scale, config=config,
        domain=domain, m1_revision=m1_revision, m2_revision=m2_revision, m1_rl_adapter_path=m1_rl_adapter_path,
        prompt_mode=prompt_mode, micro_batch_size=micro_batch_size, cache_batch_size=cache_batch_size,
        grad_checkpointing=grad_checkpointing, device=device,
        method="fork_compile_default", run_id_prefix="fork_default",
    )
    (tok_m2, shared_vocab, seeds, spec_by_seed, trackers, prompts_r2_by_seed, seqs_r1_by_seed,
     gen_stop, vllm_max_num_seqs, eff_cache_bs_m2, eff_cache_bs_m1, eff_softmax_chunk, eff_grad_ckpt,
     eff_micro_bs) = (
        st["tok_m2"], st["shared_vocab"], st["seeds"], st["spec_by_seed"], st["trackers"],
        st["prompts_r2_by_seed"], st["seqs_r1_by_seed"], st["gen_stop"], st["vllm_max_num_seqs"],
        st["eff_cache_bs_m2"], st["eff_cache_bs_m1"], st["eff_softmax_chunk"], st["eff_grad_ckpt"],
        st["eff_micro_bs"],
    )
    m2_cpu = st.pop("m2_cpu", None)
    del st

    # Stage 2: Load M2_base ONCE, attach Rank-1 adapters, and fit Round 1 across all seeds
    if m2_cpu is not None:
        student = m2_cpu.to(device)
        m2_cpu = None
    else:
        student = load_text_causal_lm(
            m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16, attn_implementation="auto"
        )
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=config.rank)

    results_by_seed: dict[int, dict[str, Any]] = {}
    r2_seeds: list[int] = []
    r1_tmp_root = Path(tempfile.mkdtemp(prefix="fork_ms_r1_"))
    r1_pt_by_seed: dict[int, Path] = {}
    r1_peft_by_seed: dict[int, str] = {}

    try:
        for s in seeds:
            diag = compute_shift_diagnostics(seqs_r1_by_seed[s], fork_frac=config.fork_frac, clip_val=config.clip_val)
            run_r2 = should_run_round2(diag, tau_delta=config.tau_delta)
            targets_r1, stats_r1 = build_target_probs(
                seqs_r1_by_seed[s],
                shift_mode="raw_rl",
                mask_mode="fork",
                fork_frac=config.fork_frac,
                clip_val=config.clip_val,
                seed=s,
            )
            r1_save = spec_by_seed[s]["save_path"] if not run_r2 else None
            fit_r1 = fit_rank_adapter_kl(
                student,
                adapters,
                seqs_r1_by_seed[s],
                targets_r1,
                shared_vocab=shared_vocab,
                pad_token_id=tok_m2.pad_token_id,
                epochs=config.epochs_r1,
                batch_size=config.batch_size,
                micro_batch_size=eff_micro_bs,
                lr=config.base_lr,
                eta_min=config.eta_min,
                grad_clip=config.grad_clip,
                grad_checkpointing=eff_grad_ckpt,
                seed=s,
                device=device,
                alpha=config.alpha,
                save_path=r1_save,
                tracker=trackers[s],
                warm_start=False,
                auto_lr=True,
                ref_key="lp_m2",
                warmup_frac=config.warmup_frac,
                restore_best_epoch=True,
                stage_name="adapter_fit",
            )
            results_by_seed[s] = {
                "config": config.to_dict(),
                "shared_vocab": shared_vocab,
                "shift_diagnostics": diag,
                "auto_triggered_round2": run_r2,
                "rounds_executed": 1,
                "round1": {"mask_stats": stats_r1, "fit": fit_r1},
            }
            if run_r2:
                r2_seeds.append(s)
                pt_s = r1_tmp_root / f"r1_s{s}.pt"
                save_rank_adapters(adapters, pt_s)
                r1_pt_by_seed[s] = pt_s
                peft_s, _ = export_adapters_as_peft_dir(
                    [AdapterSpec(path=str(pt_s), scale=config.alpha)],
                    r1_tmp_root / f"peft_s{s}",
                )
                r1_peft_by_seed[s] = peft_s

        # Stage 3: Batched Round-2 across all seeds that triggered R2 (1 vLLM boot, 1 M1_base, 1 M1_rl!)
        if r2_seeds:
            student.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

            seqs_r2_by_seed: dict[int, list[dict[str, Any]]] = {}
            uncached_r2_seeds: list[int] = []
            for s in r2_seeds:
                c2 = spec_by_seed[s].get("cache_r2_path")
                f2 = Path(c2) if c2 else None
                if f2 is not None and f2.exists():
                    obj2 = torch.load(f2, map_location="cpu", weights_only=False)
                    seqs_r2_by_seed[s] = obj2["seqs"]
                    pt2 = obj2.get("timing", {})
                    if pt2.get("prefix_gen_sec", 0.0) > 0:
                        trackers[s].record_stage("prefix_gen", float(pt2["prefix_gen_sec"]))
                    if pt2.get("logit_cache_sec", 0.0) > 0:
                        trackers[s].record_stage("logit_cache", float(pt2["logit_cache_sec"]))
                else:
                    uncached_r2_seeds.append(s)

            if uncached_r2_seeds:
                t_g2 = time.perf_counter()
                if should_prefer_merged_vllm(m2_base):
                    for s in uncached_r2_seeds:
                        with MergedModelContext(
                            m2_base, [AdapterSpec(path=str(r1_pt_by_seed[s]), scale=config.alpha)], revision=m2_revision
                        ) as merged_dir:
                            seqs_r2_by_seed[s] = generate_unlabeled_prefixes_vllm(
                                merged_dir,
                                prompts_r2_by_seed[s],
                                seed=s + 1000,
                                max_new_tokens=config.max_new_tokens,
                                stop=gen_stop,
                                max_num_seqs=vllm_max_num_seqs,
                            )
                else:
                    try:
                        grouped_r2 = generate_unlabeled_prefixes_vllm_grouped(
                            m2_base,
                            [
                                {"prompts": prompts_r2_by_seed[s], "seed": s + 1000, "lora_path": r1_peft_by_seed[s]}
                                for s in uncached_r2_seeds
                            ],
                            revision=m2_revision,
                            max_new_tokens=config.max_new_tokens,
                            stop=gen_stop,
                            max_lora_rank=max(8, config.rank),
                            max_num_seqs=vllm_max_num_seqs,
                        )
                        for s, seqs in zip(uncached_r2_seeds, grouped_r2):
                            seqs_r2_by_seed[s] = seqs
                    except Exception:
                        for s in uncached_r2_seeds:
                            with MergedModelContext(
                                m2_base,
                                [AdapterSpec(path=str(r1_pt_by_seed[s]), scale=config.alpha)],
                                revision=m2_revision,
                            ) as merged_dir:
                                seqs_r2_by_seed[s] = generate_unlabeled_prefixes_vllm(
                                    merged_dir,
                                    prompts_r2_by_seed[s],
                                    seed=s + 1000,
                                    max_new_tokens=config.max_new_tokens,
                                    stop=gen_stop,
                                    max_num_seqs=vllm_max_num_seqs,
                                )
                r2_gen_sec = (time.perf_counter() - t_g2) / len(uncached_r2_seeds)
                for s in uncached_r2_seeds:
                    trackers[s].record_stage("prefix_gen", r2_gen_sec)

                t_c2 = time.perf_counter()
                student.to(device)
                flat_r2 = [seq for s in uncached_r2_seeds for seq in seqs_r2_by_seed[s]]
                for ad in adapters.values():
                    ad.scale = 0.0
                cache_m2_topk_batched(
                    student,
                    flat_r2,
                    shared_vocab=shared_vocab,
                    top_k=config.top_k,
                    pad_token_id=tok_m2.pad_token_id,
                    batch_size=eff_cache_bs_m2,
                    softmax_chunk=eff_softmax_chunk,
                    device=device,
                )
                for s in uncached_r2_seeds:
                    load_rank_adapters(adapters, r1_pt_by_seed[s])
                    for ad in adapters.values():
                        ad.scale = config.alpha
                    b2_s = list(seqs_r1_by_seed[s]) + list(seqs_r2_by_seed[s])
                    cache_student_at_topidx_batched(
                        student,
                        b2_s,
                        lp_key="lp_pi1",
                        ent_key="ent_pi1",
                        shared_vocab=shared_vocab,
                        pad_token_id=tok_m2.pad_token_id,
                        batch_size=eff_cache_bs_m2,
                        softmax_chunk=eff_softmax_chunk,
                        device=device,
                    )
                if not can_keep_student_on_gpu_during_teacher(m1_base, m2_base):
                    student.to("cpu")
                    gc.collect()
                    torch.cuda.empty_cache()

                raw_eos_m2 = tok_m2.eos_token_id
                eos_m2_scalar = int(raw_eos_m2[0]) if isinstance(raw_eos_m2, (list, tuple)) else (int(raw_eos_m2) if raw_eos_m2 is not None else 0)
                cache_teacher_at_topidx_batched(
                    m1_base,
                    flat_r2,
                    key="lp_m1_base",
                    shared_vocab=shared_vocab,
                    eos_token_id=eos_m2_scalar,
                    pad_token_id=tok_m2.pad_token_id,
                    revision=m1_revision,
                    batch_size=eff_cache_bs_m1,
                    softmax_chunk=eff_softmax_chunk,
                    device=device,
                )
                cache_teacher_at_topidx_batched(
                    m1_rl,
                    flat_r2,
                    key="lp_m1_rl",
                    shared_vocab=shared_vocab,
                    eos_token_id=eos_m2_scalar,
                    pad_token_id=tok_m2.pad_token_id,
                    revision=m1_revision if m1_rl_adapter_path is not None else None,
                    adapter_path=m1_rl_adapter_path,
                    batch_size=eff_cache_bs_m1,
                    softmax_chunk=eff_softmax_chunk,
                    device=device,
                )
                r2_cache_sec = (time.perf_counter() - t_c2) / len(uncached_r2_seeds)
                for s in uncached_r2_seeds:
                    trackers[s].record_stage("logit_cache", r2_cache_sec)
                    c2 = spec_by_seed[s].get("cache_r2_path")
                    if c2:
                        f2 = Path(c2)
                        f2.parent.mkdir(parents=True, exist_ok=True)
                        tmp_f2 = f2.with_name(f".{f2.name}.{os.getpid()}.tmp")
                        torch.save(
                            {"seqs": seqs_r2_by_seed[s], "timing": {"prefix_gen_sec": r2_gen_sec, "logit_cache_sec": r2_cache_sec}},
                            tmp_f2,
                        )
                        os.replace(tmp_f2, f2)

            student.to(device)
            for s in r2_seeds:
                load_rank_adapters(adapters, r1_pt_by_seed[s])
                b2_s = list(seqs_r1_by_seed[s]) + list(seqs_r2_by_seed[s])
                if not all("lp_pi1" in x and "ent_pi1" in x for x in b2_s):
                    with trackers[s].stage("logit_cache"):
                        for ad in adapters.values():
                            ad.scale = config.alpha
                        cache_student_at_topidx_batched(
                            student,
                            b2_s,
                            lp_key="lp_pi1",
                            ent_key="ent_pi1",
                            shared_vocab=shared_vocab,
                            pad_token_id=tok_m2.pad_token_id,
                            batch_size=eff_cache_bs_m2,
                            softmax_chunk=eff_softmax_chunk,
                            device=device,
                        )
                targets_r2, stats_r2 = build_round2_proximal_targets(
                    b2_s, fork_frac=config.fork_frac, clip_val=config.clip_val
                )
                fit_r2 = fit_rank_adapter_kl(
                    student,
                    adapters,
                    b2_s,
                    targets_r2,
                    shared_vocab=shared_vocab,
                    pad_token_id=tok_m2.pad_token_id,
                    epochs=config.epochs_r2,
                    batch_size=config.batch_size,
                    micro_batch_size=eff_micro_bs,
                    lr=config.base_lr,
                    eta_min=config.eta_min,
                    grad_clip=config.grad_clip,
                    grad_checkpointing=eff_grad_ckpt,
                    seed=s + 1000,
                    device=device,
                    alpha=config.alpha,
                    save_path=spec_by_seed[s]["save_path"],
                    tracker=trackers[s],
                    warm_start=True,
                    auto_lr=True,
                    ref_key="lp_pi1",
                    warmup_frac=config.warmup_frac,
                    restore_best_epoch=True,
                    stage_name="adapter_fit",
                )
                results_by_seed[s]["rounds_executed"] = 2
                results_by_seed[s]["round2"] = {"mask_stats": stats_r2, "fit": fit_r2}
    finally:
        shutil.rmtree(r1_tmp_root, ignore_errors=True)
        del student, adapters
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    for s in seeds:
        # Align each seed's total_wall_sec / gpu_hours to its true amortized offline_e2e_sec (no 3x inflation!)
        e2e_s = (
            float(trackers[s].stage_seconds.get("prefix_gen", 0.0))
            + float(trackers[s].stage_seconds.get("logit_cache", 0.0))
            + float(trackers[s].stage_seconds.get("adapter_fit", 0.0))
        )
        trackers[s]._prior_wall_sec = 0.0
        trackers[s]._started_at = time.perf_counter() - e2e_s
        results_by_seed[s]["compute"] = trackers[s].summary()
        if ledger_path is not None:
            trackers[s].append_ledger(ledger_path)
    return results_by_seed


ALLTOK_RAW_ARM = "alltok_raw_1r"


def compile_alltok_raw_arm_multiseed(
    *,
    m1_base: str,
    m1_rl: str,
    m2_base: str,
    seed_specs: Sequence[dict[str, Any]],
    scale: str = "",
    config: ForkCompileDefaultConfig = DEFAULT_CONFIG,
    domain: str = "math",
    m1_revision: str | None = None,
    m2_revision: str | None = None,
    m1_rl_adapter_path: str | Path | None = None,
    prompt_mode: str = "base",
    micro_batch_size: int = 16,
    cache_batch_size: int = 24,
    grad_checkpointing: bool = False,
    device: str = "cuda",
    ledger_path: str | Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Comparison arm (not the method): ForkCompile-Default Round 1 with every token shifted.

    Identical to the locked recipe's Round-1 fit -- same R1 prefix cache (`cache_r1_path`, built by the
    shared Stage-1 code when absent), raw clipped Delta_RL target, rank, epochs, LR schedule, warmup,
    auto-LR and best-epoch restore -- except mask_mode="alltok" instead of the top-`fork_frac` forks,
    and no Round 2 (as in the Gate A AllTok-raw arm). It isolates the token-selection choice.
    Each seed_spec: {"seed", "save_path", "cache_r1_path"}.
    """
    if not seed_specs:
        return {}
    st = _multiseed_r1_stage(
        m1_base=m1_base, m1_rl=m1_rl, m2_base=m2_base, seed_specs=seed_specs, scale=scale, config=config,
        domain=domain, m1_revision=m1_revision, m2_revision=m2_revision, m1_rl_adapter_path=m1_rl_adapter_path,
        prompt_mode=prompt_mode, micro_batch_size=micro_batch_size, cache_batch_size=cache_batch_size,
        grad_checkpointing=grad_checkpointing, device=device,
        method=ALLTOK_RAW_ARM, run_id_prefix=ALLTOK_RAW_ARM,
    )
    seqs_r1_by_seed, trackers, spec_by_seed = st["seqs_r1_by_seed"], st["trackers"], st["spec_by_seed"]
    m2_cached = st.pop("m2_cpu", None)
    if m2_cached is not None:
        student = m2_cached.to(device)
        del m2_cached
    else:
        student = load_text_causal_lm(
            m2_base, revision=m2_revision, device=device, dtype=torch.bfloat16, attn_implementation="auto"
        )
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=config.rank)

    out: dict[int, dict[str, Any]] = {}
    try:
        for s in st["seeds"]:
            if not seqs_r1_by_seed[s]:
                raise RuntimeError(f"empty Round-1 prefix cache for seed {s}")
            targets, mask_stats = build_target_probs(
                seqs_r1_by_seed[s], shift_mode="raw_rl", mask_mode="alltok", fork_frac=config.fork_frac,
                clip_val=config.clip_val, seed=s,
            )
            fit = fit_rank_adapter_kl(
                student,
                adapters,
                seqs_r1_by_seed[s],
                targets,
                shared_vocab=st["shared_vocab"],
                pad_token_id=st["tok_m2"].pad_token_id,
                epochs=config.epochs_r1,
                batch_size=config.batch_size,
                micro_batch_size=st["eff_micro_bs"],
                lr=config.base_lr,
                eta_min=config.eta_min,
                grad_clip=config.grad_clip,
                grad_checkpointing=st["eff_grad_ckpt"],
                seed=s,
                device=device,
                save_path=spec_by_seed[s]["save_path"],
                tracker=trackers[s],
                warm_start=False,
                auto_lr=True,
                ref_key="lp_m2",
                warmup_frac=config.warmup_frac,
                restore_best_epoch=True,
                stage_name="adapter_fit",
                alpha=config.alpha,
            )
            st_sec = getattr(trackers[s], "stage_seconds", {})
            e2e_s = (
                float(st_sec.get("prefix_gen", 0.0))
                + float(st_sec.get("logit_cache", 0.0))
                + float(st_sec.get("adapter_fit", 0.0))
            )
            trackers[s]._prior_wall_sec = 0.0
            trackers[s]._started_at = time.perf_counter() - e2e_s
            compute_s = trackers[s].summary()
            if ledger_path is not None:
                trackers[s].append_ledger(ledger_path)
            out[s] = {
                "arm": ALLTOK_RAW_ARM,
                "config": {**config.to_dict(), "mask_mode": "alltok", "shift_mode": "raw_rl", "rounds": 1},
                "mask_stats": mask_stats,
                "fit": fit,
                "compute": compute_s,
                "adapter_path": str(spec_by_seed[s]["save_path"]),
            }
    finally:
        for ad in adapters.values():
            ad.reset_adapter()
        del student, adapters, st
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    return out
