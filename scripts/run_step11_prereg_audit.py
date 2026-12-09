#!/usr/bin/env python3
"""Step 11 — Model-Centric Step-0 Prospective Audits on All 6 Unseen Pairs (Phase 4).

Computes Step-0 diagnostics ONLY (gamma_CSH on full N=500 MATH-500 + Hard L4-5 + stratified N=120,
matched temperature-sharpening null T*, and excess fork absorption over null) BEFORE any unseen
transfer compilation or RELEX training:

  1. qwen25_7b_to_qwen3_8b         (Qwen2.5-7B-SimpleRL  -> Qwen3-8B-Base, same vocab 151k)
  2. qwen25_14b_to_qwen3_14b       (Qwen2.5-14B-SimpleRL -> Qwen3-14B-Base, same vocab 151k)
  3. olmo3_s1_to_s2_7b             (OLMo-3 S1 RL Teacher -> OLMo-3 S2 Base, same vocab 100k)
  4. qwen25_14b_to_llama31_8b      (Qwen2.5-14B-SimpleRL -> Llama-3.1-8B-Base 4-shot, 151k->128k)
  5. olmo3_7b_rlzero_to_qwen3_8b   (OLMo-3-7B-RLZero     -> Qwen3-8B-Base, 100k->151k)
  6. qwen25_14b_to_qwen35_9b       (Qwen2.5-14B-SimpleRL -> Qwen3.5-9B-Base, 151k->248k, DeltaNet)

Audited & hardened for 40 GB A100 safety and maximum throughput:
  - Symmetric prompt-mode gamma_CSH (4-shot Qwen2.5-14B-SimpleRL vs 4-shot Llama-3.1-8B-Base).
  - Exact Gate-B base_eval reuse (seed-checked) for Qwen3.5-9B-Base and Llama-3.1-8B 0-shot ref.
  - Fused single-pass same+cross scoring for Qwen3-8B-Base; model-centric loading for 14B models.
  - OLMo-3 Stage-1 MHA-safe GRPO (gen_chunk=16, frozen base params, fp32 logsumexp, 1-epoch on-policy).
  - Incremental disk caching of every vLLM eval, prefix pack, HF score, and pair report.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.offline_compiler import load_text_causal_lm
from src.compiler.rank_adapter import attach_rank_adapters
from src.compiler.step0_audit import (
    FROZEN_GAMMA_CSH_THRESHOLD,
    TEMP_GRID,
    cache_student_audit_single_pass,
    compute_cold_start_audit,
    predict_regime,
    prepare_cross_tokenizer_alignment_table,
    score_same_tokenizer_tokens,
    score_teacher_cross_tokenizer_shared_support,
    stratified_math500_indices,
    summarize_absorption_metrics,
)
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import load_benchmark
from src.eval_harness.model_loader import (
    AdapterSpec,
    _choose_fast_merge_dir,
    merge_rank_adapters_into_model,
)
from src.eval_harness.runner import VLLMEvaluator, atomic_write_json, score_math_generations

OLMO_BASE_REPO = "allenai/Olmo-3-1025-7B"
OLMO_S1_REV = "stage1-step1413814"
OLMO_S2_REV = "stage2-step47684"
OLMO_S1_TEACHER_ADAPTER = Path("results/adapters/olmo3_s1_rl_teacher_s42.pt")

PAIR_SPECS: dict[str, dict[str, Any]] = {
    "qwen25_7b_to_qwen3_8b": {
        "pillar": "Pillar 1 (Forward Same-Size)",
        "mode": "same_tokenizer",
        "prompt_mode": "base",
        "m1_base_key": "qwen25_7b_base",
        "m1_rl_key": "qwen25_7b_rl",
        "m1_rl_eval_key": "qwen25_7b_rl",
        "m2_base_key": "qwen3_8b_base",
        "shared_vocab": 151665,
    },
    "qwen25_14b_to_qwen3_14b": {
        "pillar": "Pillar 1 (Forward Same-Size 14B)",
        "mode": "same_tokenizer",
        "prompt_mode": "base",
        "m1_base_key": "qwen25_14b_base",
        "m1_rl_key": "qwen25_14b_rl",
        "m1_rl_eval_key": "qwen25_14b_rl",
        "m2_base_key": "qwen3_14b_base",
        "shared_vocab": 151665,
    },
    "olmo3_s1_to_s2_7b": {
        "pillar": "Pillar 2 (Open-Data Causal OLMo-3)",
        "mode": "same_tokenizer",
        "prompt_mode": "base",
        "m1_base_key": "olmo3_s1_base",
        "m1_rl_key": "olmo3_s1_rl",
        "m1_rl_eval_key": "olmo3_s1_rl",
        "m2_base_key": "olmo3_s2_base",
        "shared_vocab": None,
    },
    "qwen25_14b_to_llama31_8b": {
        "pillar": "Pillar 3 (Cross-Lab + Cross-Tokenizer)",
        "mode": "cross_tokenizer",
        "prompt_mode": "math_4shot",
        "m1_base_key": "qwen25_14b_base",
        "m1_rl_key": "qwen25_14b_rl",
        "m1_rl_eval_key": "qwen25_14b_rl_4shot",
        "m2_base_key": "llama31_8b_base_4shot",
        "shared_vocab": None,
    },
    "olmo3_7b_rlzero_to_qwen3_8b": {
        "pillar": "Pillar 3 (Cross-Lab + Cross-Tokenizer)",
        "mode": "cross_tokenizer",
        "prompt_mode": "base",
        "m1_base_key": "olmo3_main_base",
        "m1_rl_key": "olmo3_7b_rlzero_math",
        "m1_rl_eval_key": "olmo3_7b_rlzero_math",
        "m2_base_key": "qwen3_8b_base",
        "shared_vocab": None,
    },
    "qwen25_14b_to_qwen35_9b": {
        "pillar": "Pillar 4 (Cross-Arch + Cross-Tokenizer)",
        "mode": "cross_tokenizer",
        "prompt_mode": "base",
        "m1_base_key": "qwen25_14b_base",
        "m1_rl_key": "qwen25_14b_rl",
        "m1_rl_eval_key": "qwen25_14b_rl",
        "m2_base_key": "qwen35_9b_base",
        "shared_vocab": None,
    },
}

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen25_7b_base": {"hf_id": "Qwen/Qwen2.5-7B", "revision": None, "is_14b": False, "prompt_mode": "base"},
    "qwen25_7b_rl": {"hf_id": "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo", "revision": None, "is_14b": False, "prompt_mode": "base"},
    "qwen25_14b_base": {"hf_id": "Qwen/Qwen2.5-14B", "revision": None, "is_14b": True, "prompt_mode": "base"},
    "qwen25_14b_rl": {"hf_id": "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo", "revision": None, "is_14b": True, "prompt_mode": "base"},
    "qwen25_14b_rl_4shot": {"hf_id": "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo", "revision": None, "is_14b": True, "prompt_mode": "math_4shot"},
    "qwen3_8b_base": {"hf_id": "Qwen/Qwen3-8B-Base", "revision": None, "is_14b": False, "prompt_mode": "base"},
    "qwen3_14b_base": {"hf_id": "Qwen/Qwen3-14B-Base", "revision": None, "is_14b": True, "prompt_mode": "base"},
    "llama31_8b_base_4shot": {"hf_id": "NousResearch/Meta-Llama-3.1-8B", "revision": None, "is_14b": False, "prompt_mode": "math_4shot"},
    "qwen35_9b_base": {"hf_id": "Qwen/Qwen3.5-9B-Base", "revision": None, "is_14b": False, "prompt_mode": "base"},
    "olmo3_main_base": {"hf_id": OLMO_BASE_REPO, "revision": "main", "is_14b": False, "prompt_mode": "base"},
    "olmo3_7b_rlzero_math": {"hf_id": "allenai/Olmo-3-7B-RL-Zero-Math", "revision": None, "is_14b": False, "prompt_mode": "base"},
    "olmo3_s1_base": {"hf_id": OLMO_BASE_REPO, "revision": OLMO_S1_REV, "is_14b": False, "prompt_mode": "base"},
    "olmo3_s1_rl": {
        "hf_id": OLMO_BASE_REPO,
        "revision": OLMO_S1_REV,
        "adapter_path": str(OLMO_S1_TEACHER_ADAPTER),
        "is_14b": False,
        "prompt_mode": "base",
    },
    "olmo3_s2_base": {"hf_id": OLMO_BASE_REPO, "revision": OLMO_S2_REV, "is_14b": False, "prompt_mode": "base"},
}


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_tokenizer(model_key: str):
    cfg = MODEL_REGISTRY[model_key]
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if cfg.get("revision") is not None:
        kwargs["revision"] = cfg["revision"]
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def _load_hf_model(model_key: str, device: str = "cuda"):
    cfg = MODEL_REGISTRY[model_key]
    mdl = load_text_causal_lm(
        cfg["hf_id"],
        revision=cfg.get("revision"),
        device=device,
        dtype=torch.bfloat16,
    )
    adapter_path = cfg.get("adapter_path")
    if adapter_path:
        spec = AdapterSpec(path=adapter_path, scale=1.0)
        merge_rank_adapters_into_model(mdl, [spec])
    mdl.eval()
    return mdl


def _extract_gate_b_base_math500(json_path: Path, expected_seed: int) -> dict[str, Any] | None:
    """Safely load precomputed full N=500 base MATH-500 eval from a Gate B report matching `seed`."""
    if not json_path.exists():
        return None
    raw = json.loads(json_path.read_text())
    meta_seed = raw.get("meta", {}).get("seed", raw.get("seed"))
    if meta_seed is not None and int(meta_seed) != int(expected_seed):
        return None
    base_v = raw.get("base_eval", {}).get("math500") or raw.get("variants", {}).get("base", {}).get("suites", {}).get("math500")
    if base_v and len(base_v.get("per_problem_correct", [])) == 500:
        return base_v
    return None


def ensure_olmo3_s1_teacher(
    adapter_path: Path,
    *,
    steps: int = 40,
    seed: int = 42,
    prompts_per_step: int = 8,
    group_size: int = 8,
    device: str = "cuda",
) -> None:
    """Train the legacy OLMo-3 Stage-1 r=64 LoRA Dr. GRPO teacher if not cached (zero Stage-2 access).

    Hardened for 40 GB A100 + OLMo-3 full-MHA (32 KV heads):
      - Freezes all base params (including embed_tokens/lm_head/norms) before attaching LoRA.
      - Uses gen_chunk=16 (peak ~28 GB VRAM vs 43.6 GB OOM at chunk=32).
      - Disables gradient checkpointing during generate(); re-enables + use_cache=False for prefill/backward.
      - Uses exact on-policy token prefix truncation (_truncate_at_stop_strings) and fp32 logsumexp.
      - 1-epoch on-policy GRPO: lp_old = lp_cur.detach() (33% fewer forward passes), 2D (1, N) mask.
    """
    if adapter_path.exists():
        print(f"[Step 11] Found cached OLMo-3 S1 RL teacher: {adapter_path}", flush=True)
        return

    print(
        f"[Step 11] Training OLMo-3 Stage-1 r=64 LoRA Dr. GRPO teacher ({steps} steps, "
        f"{prompts_per_step}x{group_size} rollouts/step) on {OLMO_BASE_REPO}@{OLMO_S1_REV}...",
        flush=True,
    )
    from scripts.run_online_baselines import (
        BASE_MATH_STOPS,
        _build_response_gather_indices,
        _forward_selected_logits,
        _truncate_at_stop_strings,
        load_math_train_pool,
    )
    from src.compiler.rank_adapter import TemporarilyMergedLoRA, save_rank_adapters
    from src.eval_harness.verifiers import extract_boxed, math_answers_match
    from src.online.losses import compute_grpo_advantages, compute_grpo_loss

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    tok = AutoTokenizer.from_pretrained(OLMO_BASE_REPO, revision=OLMO_S1_REV, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)

    train_pool = load_math_train_pool(seed=seed)
    student = load_text_causal_lm(OLMO_BASE_REPO, revision=OLMO_S1_REV, device=device, dtype=torch.bfloat16)
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=64)
    vocab_size = int(getattr(student.config, "vocab_size", len(tok)))

    trainable = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.0)

    pool_idx = 0
    rewards_hist: list[float] = []
    gen_chunk = 16
    micro_bs = 4

    for step in range(1, steps + 1):
        ts = time.time()
        batch_items = [train_pool[(pool_idx + i) % len(train_pool)] for i in range(prompts_per_step)]
        pool_idx += prompts_per_step
        prompts = [p for p, _ in batch_items for _ in range(group_size)]
        golds = [g for _, g in batch_items for _ in range(group_size)]

        # 1. Merged-weight batched rollout generation (MHA-safe chunk=16, grad_ckpt disabled)
        student.eval()
        if hasattr(student, "gradient_checkpointing_disable"):
            student.gradient_checkpointing_disable()
        student.config.use_cache = True
        tok.padding_side = "left"
        seqs: list[dict[str, Any]] = []
        texts: list[str] = []
        with TemporarilyMergedLoRA(adapters), torch.inference_mode():
            for gst in range(0, len(prompts), gen_chunk):
                sub_p = prompts[gst : gst + gen_chunk]
                enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
                in_len = int(enc["input_ids"].shape[1])
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": 512,
                    "do_sample": True,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_id,
                }
                out = student.generate(**enc, **gen_kwargs)
                for row_i in range(out.shape[0]):
                    p_ids = enc["input_ids"][row_i][enc["attention_mask"][row_i].bool()].tolist()
                    raw_gen = out[row_i, in_len:].tolist()
                    # Strip trailing pad tokens and stop at first EOS
                    if eos_id in raw_gen:
                        raw_gen = raw_gen[: raw_gen.index(eos_id) + 1]
                    while len(raw_gen) > 1 and raw_gen[-1] == pad_id and pad_id != eos_id:
                        raw_gen.pop()
                    raw_gen_t = torch.tensor(raw_gen if raw_gen else [eos_id], dtype=torch.long)
                    g_len, txt = _truncate_at_stop_strings(tok, raw_gen_t, BASE_MATH_STOPS)
                    gen_ids = raw_gen_t[:g_len].tolist() or [eos_id]
                    texts.append(txt)
                    seqs.append(
                        {
                            "ids": torch.tensor(p_ids + gen_ids, dtype=torch.long),
                            "p_len": len(p_ids),
                            "g_len": len(gen_ids),
                        }
                    )
                del enc, out
        tok.padding_side = "right"
        student.config.use_cache = False

        rewards = torch.tensor(
            [1.0 if math_answers_match(extract_boxed(t), g) else 0.0 for t, g in zip(texts, golds)],
            dtype=torch.float32,
        )
        rewards_hist.append(float(rewards.mean().item()))
        advs = compute_grpo_advantages(rewards.view(prompts_per_step, group_size)).view(-1)

        active = [i for i, a in enumerate(advs.tolist()) if abs(a) > 1e-6]
        if not active:
            if step == 1 or step % 5 == 0 or step == steps:
                print(
                    f"  [OLMo3-S1-GRPO] step {step:02d}/{steps} | rew={rewards_hist[-1]:.3f} "
                    f"| active=0 | {time.time()-ts:.1f}s",
                    flush=True,
                )
            continue

        # 2. Precompute exact fp32 zero-copy reference log-probs (scale=0.0, use_cache=False)
        active.sort(key=lambda i: int(seqs[i]["ids"].shape[0]), reverse=True)
        total_active_toks = max(1, sum(int(seqs[i]["g_len"]) for i in active))

        ref_lps: dict[int, torch.Tensor] = {}
        for ad in adapters.values():
            ad.scale = 0.0
        with torch.inference_mode():
            for mst in range(0, len(active), micro_bs):
                mb_i = active[mst : mst + micro_bs]
                mb_seqs = [seqs[i] for i in mb_i]
                ml = max(int(s["ids"].shape[0]) for s in mb_seqs)
                inp = torch.full((len(mb_seqs), ml), pad_id, dtype=torch.long)
                msk = torch.zeros((len(mb_seqs), ml), dtype=torch.long)
                for bi, s in enumerate(mb_seqs):
                    l = int(s["ids"].shape[0])
                    inp[bi, :l] = s["ids"]
                    msk[bi, :l] = 1
                inp = inp.to(device, non_blocking=True)
                msk = msk.to(device, non_blocking=True)
                b_idx, p_idx, g_lens = _build_response_gather_indices(mb_seqs, list(range(len(mb_seqs))), device)
                t_ids = inp[b_idx, p_idx + 1]

                lg_ref = _forward_selected_logits(student, inp, msk, b_idx, p_idx, vocab_size).float()
                lp_ref = (lg_ref.gather(-1, t_ids.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg_ref, dim=-1)).cpu()
                del lg_ref, inp, msk

                off = 0
                for orig_i, gl in zip(mb_i, g_lens):
                    ref_lps[orig_i] = lp_ref[off : off + gl]
                    off += gl

        # 3. 1-epoch on-policy Dr. GRPO backward (lp_old = lp_cur.detach(), exact 2D (1, N) mask)
        for ad in adapters.values():
            ad.scale = 1.0
        student.enable_input_require_grads()
        student.gradient_checkpointing_enable()
        student.train()
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0

        for mst in range(0, len(active), micro_bs):
            mb_i = active[mst : mst + micro_bs]
            mb_seqs = [seqs[i] for i in mb_i]
            ml = max(int(s["ids"].shape[0]) for s in mb_seqs)
            inp = torch.full((len(mb_seqs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(mb_seqs), ml), dtype=torch.long)
            for bi, s in enumerate(mb_seqs):
                l = int(s["ids"].shape[0])
                inp[bi, :l] = s["ids"]
                msk[bi, :l] = 1
            inp = inp.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)
            b_idx, p_idx, g_lens = _build_response_gather_indices(mb_seqs, list(range(len(mb_seqs))), device)
            t_ids = inp[b_idx, p_idx + 1]

            lg_cur = _forward_selected_logits(student, inp, msk, b_idx, p_idx, vocab_size).float()
            lp_cur = lg_cur.gather(-1, t_ids.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg_cur, dim=-1)
            del lg_cur, inp, msk

            lp_o = lp_cur.detach()
            lp_r = torch.cat([ref_lps[i] for i in mb_i]).to(device, non_blocking=True)
            adv_tok = torch.cat([torch.full((gl,), float(advs[i].item())) for i, gl in zip(mb_i, g_lens)]).to(
                device, non_blocking=True
            )
            rmask = torch.ones_like(lp_cur)

            mb_loss_raw, _ = compute_grpo_loss(
                lp_cur.unsqueeze(0),
                lp_o.unsqueeze(0),
                lp_r.unsqueeze(0),
                adv_tok.unsqueeze(0),
                rmask.unsqueeze(0),
                kl_coef=0.01,
            )
            mb_loss = mb_loss_raw * (float(lp_cur.numel()) / float(total_active_toks))
            mb_loss.backward()
            loss_val += float(mb_loss.item())
            del mb_loss, mb_loss_raw, lp_cur, lp_o, lp_r, adv_tok, rmask

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 5 == 0 or step == steps:
            print(
                f"  [OLMo3-S1-GRPO] step {step:02d}/{steps} | rew={rewards_hist[-1]:.3f} "
                f"| active={len(active)}/{len(prompts)} | loss={loss_val:.4f} | {time.time()-ts:.1f}s",
                flush=True,
            )

    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    save_rank_adapters(adapters, adapter_path)
    atomic_write_json(
        adapter_path.with_suffix(".meta.json"),
        {
            "base_model": OLMO_BASE_REPO,
            "revision": OLMO_S1_REV,
            "rank": 64,
            "steps": steps,
            "seed": seed,
            "mean_reward_first5": round(float(np.mean(rewards_hist[:5])), 4),
            "mean_reward_last5": round(float(np.mean(rewards_hist[-5:])), 4),
            "train_sec": round(time.time() - t0, 2),
        },
    )
    print(f"[Step 11] Saved OLMo-3 S1 RL teacher -> {adapter_path} ({time.time()-t0:.1f}s)", flush=True)
    del student, adapters, opt
    _cleanup_gpu()


def run_vllm_eval_and_optional_prefixes(
    model_key: str,
    *,
    cache_dir: Path,
    need_prefixes: bool,
    seed: int = 42,
    prefix_max_new_tokens: int = 512,
    reuse_existing_eval_json: Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Run (or load cached) full MATH-500 (N=500, k=8) vLLM eval + optional 240 student prefixes in 1 load."""
    eval_path = cache_dir / f"eval_{model_key}_math500_s{seed}.json"
    pref_path = cache_dir / f"prefixes_{model_key}_240_s{seed}.pt"

    if not eval_path.exists() and reuse_existing_eval_json is not None:
        base_v = _extract_gate_b_base_math500(reuse_existing_eval_json, expected_seed=seed)
        if base_v is not None:
            atomic_write_json(
                eval_path,
                {"model_key": model_key, "reused_from": str(reuse_existing_eval_json), "seed": seed, "math500": base_v},
            )
            print(f"[Step 11] Reused cached full MATH-500 eval for {model_key} from {reuse_existing_eval_json}", flush=True)

    has_eval = eval_path.exists()
    has_pref = (not need_prefixes) or pref_path.exists()
    if has_eval and has_pref:
        print(f"[Step 11] Cache hit for {model_key} (eval={has_eval}, prefixes={need_prefixes})", flush=True)
        return json.loads(eval_path.read_text()), (pref_path if need_prefixes else None)

    cfg = MODEL_REGISTRY[model_key]
    prompt_mode = cfg["prompt_mode"]
    spec = load_benchmark("math500", prompt_mode=prompt_mode, n_samples_override=8, max_new_tokens_override=768)
    levels = [int(it["level"]) for it in spec.items]
    strat_idx = stratified_math500_indices(levels, per_level=24)

    is_14b = bool(cfg.get("is_14b", False))
    if is_14b:
        max_model_len = 2560 if prompt_mode == "math_4shot" else 2048
        max_num_seqs = 64
        max_num_batched_tokens = 4096
    else:
        max_model_len = 3072
        max_num_seqs = 512
        max_num_batched_tokens = 16384

    adapter_path = cfg.get("adapter_path")

    def _run_with_model_path(mpath: str, rev: str | None):
        from vllm import SamplingParams

        ev = VLLMEvaluator(
            mpath,
            revision=rev,
            seed=seed,
            gpu_memory_utilization=0.92,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        try:
            t0 = time.time()
            if not has_eval:
                prompts = [it["prompt"] for it in spec.items]
                sp = SamplingParams(
                    n=spec.n_samples,
                    temperature=spec.temperature,
                    top_p=spec.top_p,
                    max_tokens=spec.max_new_tokens,
                    stop=spec.stop or None,
                    seed=seed,
                )
                print(
                    f"[Step 11] vLLM MATH-500 (N=500, k=8, mode={prompt_mode}) on {model_key} ({mpath})...",
                    flush=True,
                )
                outputs = ev.llm.generate(prompts, sp)
                gens = [[o.text for o in req.outputs] for req in outputs]
                metrics = score_math_generations(spec, gens)
                metrics["wall_sec"] = round(time.time() - t0, 2)
                atomic_write_json(
                    eval_path,
                    {
                        "model_key": model_key,
                        "hf_id": cfg["hf_id"],
                        "revision": cfg.get("revision"),
                        "prompt_mode": prompt_mode,
                        "seed": seed,
                        "math500": metrics,
                    },
                )
                print(
                    f"  -> {model_key}: MATH-500 avg@8={metrics['avg_at_k']:.4f}, "
                    f"Pass@8={metrics['pass_at_k']:.4f}, Hard L4-5={metrics.get('hard_L4_5_avg_at_k', 0):.4f} "
                    f"({metrics['wall_sec']:.1f}s)",
                    flush=True,
                )

                if need_prefixes and not pref_path.exists():
                    seqs: list[dict[str, Any]] = []
                    for idx in strat_idx:
                        req = outputs[idx]
                        p_ids = list(req.prompt_token_ids)
                        for o in req.outputs[:2]:
                            g_ids = list(o.token_ids)[:prefix_max_new_tokens]
                            if not g_ids:
                                continue
                            seqs.append(
                                {
                                    "ids": torch.tensor(p_ids + g_ids, dtype=torch.long),
                                    "p_len": len(p_ids),
                                    "g_len": len(g_ids),
                                    "problem_idx": int(idx),
                                }
                            )
                    torch.save(seqs, pref_path)
                    print(f"  -> Extracted {len(seqs)} student prefixes -> {pref_path}", flush=True)
            elif need_prefixes and not pref_path.exists():
                prompts_120 = [spec.items[i]["prompt"] for i in strat_idx]
                sp = SamplingParams(
                    n=2,
                    temperature=spec.temperature,
                    top_p=spec.top_p,
                    max_tokens=prefix_max_new_tokens,
                    stop=spec.stop or None,
                    seed=seed,
                )
                print(f"[Step 11] vLLM 240 prefixes (mode={prompt_mode}) on {model_key}...", flush=True)
                outputs = ev.llm.generate(prompts_120, sp)
                seqs = []
                for idx, req in zip(strat_idx, outputs):
                    p_ids = list(req.prompt_token_ids)
                    for o in req.outputs:
                        g_ids = list(o.token_ids)[:prefix_max_new_tokens]
                        if not g_ids:
                            continue
                        seqs.append(
                            {
                                "ids": torch.tensor(p_ids + g_ids, dtype=torch.long),
                                "p_len": len(p_ids),
                                "g_len": len(g_ids),
                                "problem_idx": int(idx),
                            }
                        )
                torch.save(seqs, pref_path)
                print(f"  -> Generated {len(seqs)} student prefixes -> {pref_path}", flush=True)
        finally:
            ev.close()
            _cleanup_gpu()

    if adapter_path:
        tok = _load_tokenizer(model_key)
        mdl = _load_hf_model(model_key, device="cpu")
        merge_dir = _choose_fast_merge_dir(estimated_bytes=20 * 1024**3)
        try:
            mdl.save_pretrained(merge_dir, safe_serialization=True, max_shard_size="8GB")
            tok.save_pretrained(merge_dir)
            del mdl
            gc.collect()
            _run_with_model_path(merge_dir, None)
        finally:
            shutil.rmtree(merge_dir, ignore_errors=True)
    else:
        _run_with_model_path(cfg["hf_id"], cfg.get("revision"))

    return json.loads(eval_path.read_text()), (pref_path if need_prefixes else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 11: Step-0 Prospective Audits on all 6 unseen pairs.")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=list(PAIR_SPECS.keys()),
        choices=list(PAIR_SPECS.keys()),
        help="Subset of pairs to audit (defaults to all 6 unseen pairs).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--olmo-s1-steps", type=int, default=40)
    parser.add_argument("--cache-dir", default="results/evals/step11_cache")
    parser.add_argument("--output", default="results/evals/step11_prereg_audits.json")
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tracker = ComputeTracker(
        run_id=f"step11_prereg_audits_s{args.seed}",
        method="step0_audit",
        scale="7B-14B",
    )

    selected_pairs = {k: PAIR_SPECS[k] for k in args.pairs}
    t_global = time.time()

    report: dict[str, Any] = {
        "step": "step11_prereg_audits",
        "seed": args.seed,
        "frozen_gamma_csh_threshold": FROZEN_GAMMA_CSH_THRESHOLD,
        "temp_grid": TEMP_GRID,
        "pairs": {},
    }
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            report["pairs"] = prev.get("pairs", {})
        except Exception:
            pass

    pending_pairs = {k: v for k, v in selected_pairs.items() if k not in report["pairs"]}
    if not pending_pairs:
        print(f"[Step 11] All requested pairs already audited in {out_path}!", flush=True)
        return

    # 1. Train OLMo-3 Stage-1 legacy RL teacher if Pair 3 is pending and adapter not cached
    if "olmo3_s1_to_s2_7b" in pending_pairs:
        with tracker.stage("olmo3_s1_teacher_train"):
            ensure_olmo3_s1_teacher(
                OLMO_S1_TEACHER_ADAPTER,
                steps=args.olmo_s1_steps,
                seed=args.seed,
                device=args.device,
            )

    # 2. Part A: Single-pass vLLM MATH-500 (N=500, k=8) + student prefixes for every unique model
    student_keys = sorted({p["m2_base_key"] for p in pending_pairs.values()})
    teacher_eval_keys = sorted({p["m1_rl_eval_key"] for p in pending_pairs.values()})
    # Also ensure 0-shot qwen25_14b_rl is cached if llama 0-shot reference is present
    if "qwen25_14b_to_llama31_8b" in pending_pairs and "qwen25_14b_rl" not in teacher_eval_keys:
        teacher_eval_keys.append("qwen25_14b_rl")
    all_vllm_keys = sorted(set(student_keys) | set(teacher_eval_keys))

    eval_cache: dict[str, dict[str, Any]] = {}
    prefix_paths: dict[str, Path] = {}
    reuse_map = {
        "qwen35_9b_base": Path("results/evals/gate_b_14b_to_qwen35_9b_s42.json"),
    }

    with tracker.stage("vllm_eval_and_prefixes"):
        for mk in all_vllm_keys:
            ev_data, pref_p = run_vllm_eval_and_optional_prefixes(
                mk,
                cache_dir=cache_dir,
                need_prefixes=(mk in student_keys),
                seed=args.seed,
                reuse_existing_eval_json=reuse_map.get(mk),
            )
            eval_cache[mk] = ev_data
            if pref_p is not None:
                prefix_paths[mk] = pref_p

    spec_levels = [int(it["level"]) for it in load_benchmark("math500", prompt_mode="base").items]

    # 3. Part B: Model-centric HF absorption scoring (with incremental disk caching per model/pair!)
    student_same_scores: dict[str, dict[str, Any]] = {}
    student_cross_packs: dict[str, list[dict[str, Any]]] = {}

    with tracker.stage("hf_student_scoring"):
        for sk in student_keys:
            pairs_using_sk = [pk for pk, pv in pending_pairs.items() if pv["m2_base_key"] == sk]
            need_same = any(pending_pairs[pk]["mode"] == "same_tokenizer" for pk in pairs_using_sk)
            need_cross = any(pending_pairs[pk]["mode"] == "cross_tokenizer" for pk in pairs_using_sk)

            same_cache_p = cache_dir / f"hf_stu_same_{sk}_s{args.seed}.pt"
            cross_cache_p = cache_dir / f"hf_stu_cross_{sk}_s{args.seed}.pt"

            load_same = need_same and same_cache_p.exists()
            load_cross = need_cross and cross_cache_p.exists()
            if load_same:
                student_same_scores[sk] = torch.load(same_cache_p, map_location="cpu", weights_only=False)
            if load_cross:
                student_cross_packs[sk] = torch.load(cross_cache_p, map_location="cpu", weights_only=False)

            run_same = need_same and not load_same
            run_cross = need_cross and not load_cross
            if not (run_same or run_cross):
                print(f"[Step 11] HF student cache hit for {sk}", flush=True)
                continue

            seqs = torch.load(prefix_paths[sk], map_location="cpu", weights_only=False)
            tok_s = _load_tokenizer(sk)
            is_14b = bool(MODEL_REGISTRY[sk].get("is_14b", False))
            bs = 4 if is_14b else 8
            chunk = 128 if is_14b else 256
            same_vocabs = {
                pending_pairs[pk]["shared_vocab"]
                for pk in pairs_using_sk
                if pending_pairs[pk]["mode"] == "same_tokenizer"
            }
            sv = next(iter(same_vocabs)) if len(same_vocabs) == 1 else None

            print(
                f"[Step 11] HF single-pass scoring student {sk} ({len(seqs)} seqs, same={run_same}, cross={run_cross})...",
                flush=True,
            )
            mdl = _load_hf_model(sk, device=args.device)
            same_res, cross_res = cache_student_audit_single_pass(
                mdl,
                seqs,
                pad_token_id=int(tok_s.pad_token_id),
                need_same=run_same,
                same_shared_vocab=sv,
                need_cross=run_cross,
                top_k=64,
                batch_size=bs,
                logit_chunk_tokens=chunk,
                device=args.device,
            )
            if same_res is not None:
                student_same_scores[sk] = same_res
                torch.save(same_res, same_cache_p)
            if cross_res is not None:
                student_cross_packs[sk] = cross_res
                torch.save(cross_res, cross_cache_p)
            del mdl
            _cleanup_gpu()

    # Precompute cross-tokenizer alignment tables on CPU (< 2s per pair)
    alignment_tables: dict[str, dict[str, Any]] = {}
    for pk, pv in pending_pairs.items():
        if pv["mode"] == "cross_tokenizer":
            tok_s = _load_tokenizer(pv["m2_base_key"])
            tok_t = _load_tokenizer(pv["m1_base_key"])
            alignment_tables[pk] = prepare_cross_tokenizer_alignment_table(
                student_cross_packs[pv["m2_base_key"]],
                tok_s,
                tok_t,
                min_shared_tokens=2,
            )
            vf = float(np.mean(alignment_tables[pk]["valid_mask"]))
            print(f"  [Align] {pk}: valid aligned atomic token fraction = {vf:.4f}", flush=True)

    # Score every unique teacher base model (+TEMP_GRID) ONCE across all pairs using it
    m1_base_scores: dict[str, dict[str, Any]] = {}
    m1_rl_scores: dict[str, dict[str, Any]] = {}
    unique_m1_bases = sorted({pv["m1_base_key"] for pv in pending_pairs.values()})
    unique_m1_rls = sorted({pv["m1_rl_key"] for pv in pending_pairs.values()})

    with tracker.stage("hf_teacher_base_scoring"):
        for tbk in unique_m1_bases:
            pairs_using_tbk = [pk for pk, pv in pending_pairs.items() if pv["m1_base_key"] == tbk]
            missing_pks = []
            for pk in pairs_using_tbk:
                cp = cache_dir / f"hf_m1base_{pk}_s{args.seed}.pt"
                if cp.exists():
                    m1_base_scores[pk] = torch.load(cp, map_location="cpu", weights_only=False)
                else:
                    missing_pks.append(pk)
            if not missing_pks:
                print(f"[Step 11] HF teacher BASE cache hit for {tbk}", flush=True)
                continue

            tok_t = _load_tokenizer(tbk)
            is_14b = bool(MODEL_REGISTRY[tbk].get("is_14b", False))
            bs = 4 if is_14b else 8
            chunk = 128 if is_14b else 256

            print(f"[Step 11] HF scoring teacher BASE {tbk} (+TEMP_GRID) for pairs={missing_pks}...", flush=True)
            mdl = _load_hf_model(tbk, device=args.device)
            for pk in missing_pks:
                pv = pending_pairs[pk]
                if pv["mode"] == "same_tokenizer":
                    seqs = torch.load(prefix_paths[pv["m2_base_key"]], map_location="cpu", weights_only=False)
                    sc = score_same_tokenizer_tokens(
                        mdl,
                        seqs,
                        pad_token_id=int(tok_t.pad_token_id),
                        shared_vocab=pv["shared_vocab"],
                        temp_grid=TEMP_GRID,
                        batch_size=bs,
                        logit_chunk_tokens=chunk,
                        device=args.device,
                    )
                else:
                    sc = score_teacher_cross_tokenizer_shared_support(
                        mdl,
                        alignment_tables[pk],
                        pad_token_id=int(tok_t.pad_token_id),
                        temp_grid=TEMP_GRID,
                        batch_size=bs,
                        logit_chunk_tokens=chunk,
                        device=args.device,
                    )
                m1_base_scores[pk] = sc
                torch.save(sc, cache_dir / f"hf_m1base_{pk}_s{args.seed}.pt")
            del mdl
            _cleanup_gpu()

    with tracker.stage("hf_teacher_rl_scoring"):
        for trk in unique_m1_rls:
            pairs_using_trk = [pk for pk, pv in pending_pairs.items() if pv["m1_rl_key"] == trk]
            missing_pks = []
            for pk in pairs_using_trk:
                cp = cache_dir / f"hf_m1rl_{pk}_s{args.seed}.pt"
                if cp.exists():
                    m1_rl_scores[pk] = torch.load(cp, map_location="cpu", weights_only=False)
                else:
                    missing_pks.append(pk)
            if not missing_pks:
                print(f"[Step 11] HF teacher RL cache hit for {trk}", flush=True)
                continue

            tok_t = _load_tokenizer(trk)
            is_14b = bool(MODEL_REGISTRY[trk].get("is_14b", False))
            bs = 4 if is_14b else 8
            chunk = 128 if is_14b else 256

            print(f"[Step 11] HF scoring teacher RL {trk} for pairs={missing_pks}...", flush=True)
            mdl = _load_hf_model(trk, device=args.device)
            for pk in missing_pks:
                pv = pending_pairs[pk]
                if pv["mode"] == "same_tokenizer":
                    seqs = torch.load(prefix_paths[pv["m2_base_key"]], map_location="cpu", weights_only=False)
                    sc = score_same_tokenizer_tokens(
                        mdl,
                        seqs,
                        pad_token_id=int(tok_t.pad_token_id),
                        shared_vocab=pv["shared_vocab"],
                        temp_grid=None,
                        batch_size=bs,
                        logit_chunk_tokens=chunk,
                        device=args.device,
                    )
                else:
                    sc = score_teacher_cross_tokenizer_shared_support(
                        mdl,
                        alignment_tables[pk],
                        pad_token_id=int(tok_t.pad_token_id),
                        temp_grid=None,
                        batch_size=bs,
                        logit_chunk_tokens=chunk,
                        device=args.device,
                    )
                m1_rl_scores[pk] = sc
                torch.save(sc, cache_dir / f"hf_m1rl_{pk}_s{args.seed}.pt")
            del mdl
            _cleanup_gpu()

    # 4. Assemble exact Step-0 audit summary for every pair and save atomically after each pair
    for pk, pv in pending_pairs.items():
        m2_eval = eval_cache[pv["m2_base_key"]]["math500"]
        m1_eval = eval_cache[pv["m1_rl_eval_key"]]["math500"]
        csa = compute_cold_start_audit(
            m2_eval["per_problem_correct"],
            m1_eval["per_problem_correct"],
            n_samples=int(m2_eval["n_samples"]),
            levels=spec_levels,
        )

        if pv["mode"] == "same_tokenizer":
            s2 = student_same_scores[pv["m2_base_key"]]
            s1b = m1_base_scores[pk]
            s1r = m1_rl_scores[pk]
            abs_metrics = summarize_absorption_metrics(
                lp_m2=s2["lp"],
                lp_m1_base=s1b["lp"],
                lp_m1_rl=s1r["lp"],
                ent_m2=s2["ent"],
                ent_m1_base=s1b["ent"],
                grid_lp_m1_base=s1b["grid_lp"],
                grid_ent_m1_base=s1b["grid_ent"],
                fork_frac=0.20,
            )
        else:
            at = alignment_tables[pk]
            s1b = m1_base_scores[pk]
            s1r = m1_rl_scores[pk]
            abs_metrics = summarize_absorption_metrics(
                lp_m2=at["lp_m2_s"],
                lp_m1_base=s1b["lp_s"],
                lp_m1_rl=s1r["lp_s"],
                ent_m2=at["ent_m2_full"],
                ent_m1_base=s1b["ent_full"],
                grid_lp_m1_base=s1b["grid_lp_s"],
                grid_ent_m1_base=s1b["grid_ent_s"],
                fork_frac=0.20,
                valid_mask=at["valid_mask"],
                ent_m2_for_null=at["ent_m2_s"],
            )

        gamma_full = float(csa["math500_full"]["cold_start_hard_frac"])
        gamma_hard = float(csa["math500_hard_L4_5"]["cold_start_hard_frac"])
        gamma_120 = float(csa["math500_120_stratified"]["cold_start_hard_frac"])

        extra_0shot = None
        if pk == "qwen25_14b_to_llama31_8b":
            g0 = _extract_gate_b_base_math500(Path("results/evals/gate_b_14b_to_llama31_8b_s42.json"), expected_seed=args.seed)
            m1_0shot = eval_cache.get("qwen25_14b_rl", {}).get("math500")
            if g0 is not None and m1_0shot is not None:
                extra_0shot = compute_cold_start_audit(
                    g0["per_problem_correct"],
                    m1_0shot["per_problem_correct"],
                    n_samples=int(g0["n_samples"]),
                    levels=spec_levels,
                )

        report["pairs"][pk] = {
            "audited_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "pillar": pv["pillar"],
            "mode": pv["mode"],
            "prompt_mode": pv["prompt_mode"],
            "models": {
                "m1_base": MODEL_REGISTRY[pv["m1_base_key"]],
                "m1_rl": MODEL_REGISTRY[pv["m1_rl_eval_key"]],
                "m2_base": MODEL_REGISTRY[pv["m2_base_key"]],
            },
            "cold_start_audit": csa,
            "cold_start_audit_0shot_reference": extra_0shot,
            "absorption_audit": abs_metrics,
            "predictions": {
                "math500_full": predict_regime(gamma_full, threshold=FROZEN_GAMMA_CSH_THRESHOLD),
                "math500_hard_L4_5": predict_regime(gamma_hard, threshold=FROZEN_GAMMA_CSH_THRESHOLD),
                "math500_120_stratified": predict_regime(gamma_120, threshold=FROZEN_GAMMA_CSH_THRESHOLD),
            },
        }
        atomic_write_json(out_path, report)
        print(
            f"[Step 11 RESULT] {pk}: gamma_CSH(N=500)={gamma_full*100:.2f}% "
            f"(Hard L4-5={gamma_hard*100:.2f}%, N=120={gamma_120*100:.2f}%) -> "
            f"{report['pairs'][pk]['predictions']['math500_full']['predicted_regime']} | "
            f"T*={abs_metrics['matched_null_T']} (sat={abs_metrics['matched_null_boundary_saturated']}) | "
            f"fork_excess={abs_metrics['forks_top20pct']['excess_absorption_over_null']*100:+.2f} pp",
            flush=True,
        )

    report["total_wall_sec"] = round(time.time() - t_global, 2)
    report["compute"] = tracker.summary()
    atomic_write_json(out_path, report)
    tracker.append_ledger(args.ledger)
    print(f"[Step 11] Saved complete Step-0 audit report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
