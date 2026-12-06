#!/usr/bin/env python3
"""Unified 100%-Budget Online Baselines & Compile->RELEX Trainer (Steps 9-10, 15).

Supports:
  - grpo:          Scratch GRPO (25% / 100% budget) + automatic CPU RELEX extrapolation.
  - compile_relex: Merges --init-adapter onto M2_base (pi_compiled), anchors KL reference to
                   pi_compiled (Gate C fix!), runs GRPO + CPU RELEX at matched GPU budgets.
  - direct_opd:    Tuned Online Direct-OPD (configurable lr, shift_clip, shift_scale, kl_direction).
  - s2d_opd:       Online S2D-OPD (Not Every Token Is Worth Distilling, Sept 2026).

Uses TF32, fused AdamW, sequential/colocated teacher scoring, exact ComputeTracker wall-clock
logging, and Step 1 vLLM full-benchmark evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.offline_compiler import _forward_selected_topk_logits
from src.compiler.rank_adapter import attach_rank_adapters, merge_and_unwrap_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.benchmarks import format_math_prompt
from src.eval_harness.model_loader import AdapterSpec, merge_rank_adapters_into_model
from src.eval_harness.runner import atomic_write_json, run_evaluation_job
from src.eval_harness.verifiers import extract_boxed, math_answers_match
from src.online.losses import (
    compute_direct_opd_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
    compute_s2d_opd_loss,
)
from src.online.relex import extrapolate_relex_state_dicts


def load_math_train_pool(seed: int = 42) -> list[tuple[str, str]]:
    """Load leak-free MATH train (problem, answer) pairs (levels >= 2, deduped vs MATH-500)."""
    from datasets import load_dataset

    test_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    test_probs = {re.sub(r"\s+", " ", r["problem"].strip()) for r in test_ds}
    train_ds = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")

    pool: list[tuple[str, str]] = []
    for row in train_ds:
        pnorm = re.sub(r"\s+", " ", row["problem"].strip())
        if pnorm in test_probs:
            continue
        lvl_str = str(row.get("level", "Level 3"))
        m = re.search(r"(\d+)", lvl_str)
        if m and int(m.group(1)) < 2:
            continue
        gold = extract_boxed(str(row.get("solution", ""))) or str(row.get("answer", "")).strip()
        if not gold:
            continue
        pool.append((format_math_prompt(row["problem"]), gold))

    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


@torch.inference_mode()
def sample_rollouts_hf(
    model,
    tok,
    prompts: list[str],
    *,
    group_size: int = 8,
    max_new_tokens: int = 768,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: str = "cuda",
) -> list[dict]:
    """Generate G rollouts per prompt directly from the live student model."""
    tok.padding_side = "left"
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    flat_p = [p for p in prompts for _ in range(group_size)]
    enc = tok(flat_p, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    in_len = int(enc["input_ids"].shape[1])

    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )

    rollouts: list[dict] = []
    for bi in range(out.shape[0]):
        nonpad = enc["attention_mask"][bi].nonzero(as_tuple=True)[0]
        p_start = int(nonpad[0].item())
        p_len = in_len - p_start
        gen = out[bi, in_len:]
        eos_pos = (gen == tok.eos_token_id).nonzero(as_tuple=True)[0]
        g_len = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(gen.shape[0])
        g_len = max(1, g_len)
        full_ids = torch.cat([out[bi, p_start:in_len], gen[:g_len]], dim=0).cpu()
        text = tok.decode(gen[:g_len], skip_special_tokens=True)
        rollouts.append({"ids": full_ids, "p_len": p_len, "g_len": g_len, "text": text})
    return rollouts


@torch.inference_mode()
def score_chosen_logprobs(model, rollouts: list[dict], pad_token_id: int, device: str = "cuda") -> list[torch.Tensor]:
    """Score per-token log-prob of each generated response token under `model`."""
    model.eval()
    out_lps: list[torch.Tensor] = []
    for st in range(0, len(rollouts), 8):
        sub = rollouts[st : st + 8]
        max_l = max(int(r["ids"].shape[0]) for r in sub)
        inp = torch.full((len(sub), max_l), pad_token_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, r in enumerate(sub):
            L = int(r["ids"].shape[0])
            inp[bi, :L] = r["ids"].to(device)
            msk[bi, :L] = 1
        logits = model(input_ids=inp, attention_mask=msk).logits
        for bi, r in enumerate(sub):
            p_len, g_len = r["p_len"], r["g_len"]
            lg = logits[bi, p_len - 1 : p_len + g_len - 1].float()
            tgt = r["ids"][p_len : p_len + g_len].to(device)
            lp = F.log_softmax(lg, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            out_lps.append(lp.cpu())
    return out_lps


@torch.inference_mode()
def score_topk_logprobs_at_idx(
    model,
    rollouts: list[dict],
    *,
    shared_vocab: int,
    top_k: int = 32,
    pad_token_id: int = 0,
    eos_token_id: int = 0,
    top_idx_list: list[torch.Tensor] | None = None,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Score top-K logprobs (if top_idx_list is None, picks top-K from `model`; else gathers at top_idx_list)."""
    model.eval()
    lps_out: list[torch.Tensor] = []
    idx_out: list[torch.Tensor] = []
    for st in range(0, len(rollouts), 8):
        sub = rollouts[st : st + 8]
        max_l = max(int(r["ids"].shape[0]) for r in sub)
        inp = torch.full((len(sub), max_l), pad_token_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, r in enumerate(sub):
            ids = r["ids"].clone()
            ids[ids >= shared_vocab] = eos_token_id
            L = int(ids.shape[0])
            inp[bi, :L] = ids.to(device)
            msk[bi, :L] = 1
        logits = model(input_ids=inp, attention_mask=msk).logits
        eff_v = min(shared_vocab, int(logits.shape[-1]))
        for bi, r in enumerate(sub):
            p_len, g_len = r["p_len"], r["g_len"]
            lg = logits[bi, p_len - 1 : p_len + g_len - 1, :eff_v].float()
            log_z = torch.logsumexp(lg, dim=-1, keepdim=True)
            if top_idx_list is None:
                top_lg, tidx = torch.topk(lg, k=top_k, dim=-1)
                lps_out.append((top_lg - log_z).cpu())
                idx_out.append(tidx.to(torch.int32).cpu())
            else:
                tidx = top_idx_list[st + bi].long().to(device)
                lps_out.append((lg.gather(-1, tidx) - log_z).cpu())
                idx_out.append(top_idx_list[st + bi])
    return lps_out, idx_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 100%-budget Online Baselines & Compile->RELEX")
    parser.add_argument("--method", choices=["grpo", "compile_relex", "direct_opd", "s2d_opd"], required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--m1-base", default=None, help="Required for direct_opd and s2d_opd")
    parser.add_argument("--m1-rl", default=None, help="Required for direct_opd and s2d_opd")
    parser.add_argument("--init-adapter", default=None, help="PATH or PATH:SCALE for compile_relex warm-start")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--steps", type=int, default=80, help="80 = 100%% budget, 20 = 25%% budget")
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--shift-clip", type=float, default=3.0)
    parser.add_argument("--shift-scale", type=float, default=1.0)
    parser.add_argument("--kl-direction", choices=["reverse", "forward"], default="reverse")
    parser.add_argument("--s2d-keep-frac", type=float, default=0.20)
    parser.add_argument("--lora-rank", type=int, default=0, help="0 = full-parameter; >0 = LoRA (recommended 64 for 7B-14B)")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--relex-steps", nargs="*", type=int, default=[15, 20], help="Checkpoints saved for CPU RELEX")
    parser.add_argument("--relex-target-step", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--ckpt-dir", default="artifacts/checkpoints/online")
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if args.method in ("direct_opd", "s2d_opd") and (not args.m1_base or not args.m1_rl):
        raise ValueError(f"--m1-base and --m1-rl are required for {args.method}")
    if args.method == "compile_relex" and not args.init_adapter:
        raise ValueError("--init-adapter is required for compile_relex")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ckpt_root = Path(args.ckpt_dir) / f"{args.scale}_{args.method}_s{args.seed}"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.output)

    tracker = ComputeTracker(run_id=ckpt_root.name, scale=args.scale, method=args.method)

    tok = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    shared_vocab = len(tok)
    if args.m1_base:
        tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
        shared_vocab = min(shared_vocab, len(tok_m1))

    # Load base student (+ merge compiled adapter in-place if compile_relex)
    student = AutoModelForCausalLM.from_pretrained(
        args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to("cuda")
    if args.init_adapter:
        merge_rank_adapters_into_model(student, [AdapterSpec.parse(args.init_adapter)])

    # Save exact starting reference weights (pi_compiled for compile_relex, M2_base otherwise!)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to("cpu")
    if args.init_adapter:
        merge_rank_adapters_into_model(ref_model, [AdapterSpec.parse(args.init_adapter)])
    ref_model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    if args.lora_rank > 0:
        for p in student.parameters():
            p.requires_grad = False
        lora_ads = attach_rank_adapters(student, rank=args.lora_rank)
        trainable = [p for ad in lora_ads.values() for p in (ad.lora_A, ad.lora_B)]
        # Track starting LoRA state dict for CPU RELEX extrapolation when LoRA is active
        relex_base_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if "lora_" in k}
    else:
        lora_ads = None
        trainable = [p for p in student.parameters() if p.requires_grad]
        relex_base_sd = base_sd_cpu

    if args.grad_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable()
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

    try:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=True)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    # Load teachers on CPU RAM for fast swap if OPD
    m1_base_cpu, m1_rl_cpu = None, None
    if args.method in ("direct_opd", "s2d_opd"):
        m1_base_cpu = AutoModelForCausalLM.from_pretrained(
            args.m1_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        )
        m1_rl_cpu = AutoModelForCausalLM.from_pretrained(
            args.m1_rl, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        )

    pool = load_math_train_pool(seed=args.seed)
    relex_snaps: list[tuple[int, dict[str, torch.Tensor]]] = []
    step_logs: list[dict] = []
    pool_idx = 0

    with tracker.stage("online_train"):
        for step in range(1, args.steps + 1):
            batch_pairs = [pool[(pool_idx + j) % len(pool)] for j in range(args.prompts_per_step)]
            pool_idx += args.prompts_per_step
            prompts = [p for p, _ in batch_pairs]
            golds = [g for _, g in batch_pairs]

            G = args.group_size if args.method in ("grpo", "compile_relex") else 2
            rollouts = sample_rollouts_hf(
                student, tok, prompts, group_size=G, max_new_tokens=args.max_new_tokens
            )

            if args.method in ("grpo", "compile_relex"):
                # Binary verifier rewards + exact group-relative advantages
                rew_list = []
                for pi, g in enumerate(golds):
                    grp = rollouts[pi * G : (pi + 1) * G]
                    rew_list.append([1.0 if math_answers_match(extract_boxed(r["text"]), g) else 0.0 for r in grp])
                rewards = torch.tensor(rew_list, dtype=torch.float32)  # (B, G)
                advs = compute_grpo_advantages(rewards, dr_grpo=True).reshape(-1)  # (B*G,)

                lp_old_list = score_chosen_logprobs(student, rollouts, tok.pad_token_id)
                ref_model.to("cuda")
                lp_ref_list = score_chosen_logprobs(ref_model, rollouts, tok.pad_token_id)
                ref_model.to("cpu")
                torch.cuda.empty_cache()

                student.train()
                if hasattr(student, "config"):
                    student.config.use_cache = False
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for ri, r in enumerate(rollouts):
                    ids = r["ids"].unsqueeze(0).to("cuda")
                    p_len, g_len = r["p_len"], r["g_len"]
                    lg = student(input_ids=ids).logits[0, p_len - 1 : p_len + g_len - 1].float()
                    tgt = r["ids"][p_len : p_len + g_len].to("cuda")
                    lp_cur = F.log_softmax(lg, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    rmask = torch.ones(g_len, device="cuda")
                    loss_i, _ = compute_grpo_loss(
                        lp_cur.unsqueeze(0),
                        lp_old_list[ri].to("cuda").unsqueeze(0),
                        lp_ref_list[ri].to("cuda").unsqueeze(0),
                        advs[ri : ri + 1].to("cuda"),
                        rmask.unsqueeze(0),
                        kl_coef=args.kl_coef,
                    )
                    (loss_i / len(rollouts)).backward()
                    step_loss += float(loss_i.item()) / len(rollouts)

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                step_logs.append({"step": step, "mean_reward": round(float(rewards.mean().item()), 4), "loss": round(step_loss, 5)})
            else:
                # Online Direct-OPD or Online S2D-OPD
                ref_model.to("cuda")
                lp_m2_list, tidx_list = score_topk_logprobs_at_idx(
                    ref_model, rollouts, shared_vocab=shared_vocab, top_k=32,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
                ref_model.to("cpu")
                torch.cuda.empty_cache()

                m1_base_cpu.to("cuda")
                lp_m1b_list, _ = score_topk_logprobs_at_idx(
                    m1_base_cpu, rollouts, shared_vocab=shared_vocab, top_k=32,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                )
                m1_base_cpu.to("cpu")
                torch.cuda.empty_cache()

                m1_rl_cpu.to("cuda")
                lp_m1r_list, _ = score_topk_logprobs_at_idx(
                    m1_rl_cpu, rollouts, shared_vocab=shared_vocab, top_k=32,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, top_idx_list=tidx_list,
                )
                m1_rl_cpu.to("cpu")
                torch.cuda.empty_cache()

                student.train()
                if hasattr(student, "config"):
                    student.config.use_cache = False
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for ri, r in enumerate(rollouts):
                    ids = r["ids"].unsqueeze(0).to("cuda")
                    msk = torch.ones_like(ids)
                    p_len, g_len = r["p_len"], r["g_len"]
                    b_idx = torch.zeros(g_len, dtype=torch.long, device="cuda")
                    p_idx = torch.arange(p_len - 1, p_len + g_len - 1, dtype=torch.long, device="cuda")
                    tidx = tidx_list[ri].long().to("cuda")
                    lg_k = _forward_selected_topk_logits(student, ids, msk, b_idx, p_idx, tidx, shared_vocab).float()
                    rmask = torch.ones(g_len, device="cuda")
                    if args.method == "direct_opd":
                        loss_i, _ = compute_direct_opd_loss(
                            lg_k, lp_m2_list[ri].to("cuda"), lp_m1b_list[ri].to("cuda"), lp_m1r_list[ri].to("cuda"),
                            rmask, shift_clip=args.shift_clip, shift_scale=args.shift_scale, kl_direction=args.kl_direction,
                        )
                    else:
                        loss_i, _ = compute_s2d_opd_loss(
                            lg_k, lp_m2_list[ri].to("cuda"), lp_m1b_list[ri].to("cuda"), lp_m1r_list[ri].to("cuda"),
                            rmask, keep_frac=args.s2d_keep_frac, shift_clip=args.shift_clip,
                            shift_scale=args.shift_scale, kl_direction=args.kl_direction,
                        )
                    (loss_i / len(rollouts)).backward()
                    step_loss += float(loss_i.item()) / len(rollouts)

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                step_logs.append({"step": step, "loss": round(step_loss, 5)})

            if step in args.relex_steps and args.method in ("grpo", "compile_relex"):
                if args.lora_rank > 0:
                    snap = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if "lora_" in k}
                else:
                    snap = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                relex_snaps.append((step, snap))

            if step % 5 == 0 or step == args.steps:
                print(f"[{args.method} step {step}/{args.steps}] {step_logs[-1]}", flush=True)

    # Optional CPU RELEX extrapolation before unwrapping/saving
    relex_dir = None
    relex_stats = None
    relex_sd = None
    if len(relex_snaps) >= 2 and args.method in ("grpo", "compile_relex"):
        with tracker.stage("relex_cpu"):
            relex_sd, relex_stats = extrapolate_relex_state_dicts(
                relex_base_sd,
                relex_snaps,
                target_step=args.relex_target_step,
                out_dtype=torch.float32 if args.lora_rank > 0 else torch.bfloat16,
            )

    # Save final trained model (unwrapped to clean HF format so vLLM loads it seamlessly)
    final_dir = ckpt_root / "final"
    if args.lora_rank > 0:
        final_lora_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if "lora_" in k}
        merge_and_unwrap_rank_adapters(student)
        student.save_pretrained(final_dir, safe_serialization=True)
        tok.save_pretrained(final_dir)
        if relex_sd is not None:
            # Reload clean base_sd_cpu into unwrapped student, attach LoRA, load extrapolated LoRA, merge & save
            student.load_state_dict(base_sd_cpu)
            attach_rank_adapters(student, rank=args.lora_rank)
            student.load_state_dict(relex_sd, strict=False)
            merge_and_unwrap_rank_adapters(student)
            relex_dir = ckpt_root / f"relex_t{args.relex_target_step}"
            student.save_pretrained(relex_dir, safe_serialization=True)
            tok.save_pretrained(relex_dir)
    else:
        student.save_pretrained(final_dir, safe_serialization=True)
        tok.save_pretrained(final_dir)
        if relex_sd is not None:
            student.load_state_dict(relex_sd)
            relex_dir = ckpt_root / f"relex_t{args.relex_target_step}"
            student.save_pretrained(relex_dir, safe_serialization=True)
            tok.save_pretrained(relex_dir)

    del student, ref_model, m1_base_cpu, m1_rl_cpu
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "meta": vars(args),
        "step_logs": step_logs,
        "relex_stats": relex_stats,
        "compute": tracker.summary(),
        "final_ckpt": str(final_dir),
        "relex_ckpt": str(relex_dir) if relex_dir else None,
    }
    tracker.append_ledger()
    atomic_write_json(out_file, report)

    if not args.skip_eval:
        final_eval = run_evaluation_job(
            model=str(final_dir),
            suites=args.suites,
            output_path=str(out_file.with_name(f"{out_file.stem}_final_eval.json")),
            seed=args.seed,
        )
        report["final_eval"] = final_eval["benchmarks"]
        if relex_dir is not None:
            relex_eval = run_evaluation_job(
                model=str(relex_dir),
                suites=args.suites,
                output_path=str(out_file.with_name(f"{out_file.stem}_relex_eval.json")),
                seed=args.seed,
            )
            report["relex_eval"] = relex_eval["benchmarks"]
        atomic_write_json(out_file, report)


if __name__ == "__main__":
    main()
