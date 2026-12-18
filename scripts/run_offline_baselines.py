#!/usr/bin/env python3
"""Matched-Data Offline Rank-1 Baselines Runner: Rank-1 LoRA SFT & Rank-1 Offline DPO (Step 15).

Trains strong, zero-verifier Rank-1 LoRA SFT and Rank-1 Offline DPO baselines on the EXACT same
256 unlabeled calibration prompts and EXACT same Rank-1 LoRA parameterization as ForkCompile-Default,
then evaluates all variants in a single hot-swap multi-LoRA vLLM session.

Usage:
  python3 scripts/run_offline_baselines.py \
      --m1-rl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo \
      --m2-base Qwen/Qwen3-1.7B-Base \
      --scale 1.7B --seed 42 \
      --suites math500 amc23 \
      --output results/evals/step15_offline_baselines_1.7b_s42.json
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.default_recipe import prefix_stop_strings
from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft
from src.compiler.offline_compiler import (
    generate_unlabeled_prefixes_vllm,
    load_text_causal_lm,
    load_unlabeled_code_calibration_prompts,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import attach_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.model_loader import AdapterSpec, MergedModelContext
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session, recommend_max_model_len


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _is_large_model(model_id: str) -> bool:
    low = model_id.lower()
    return any(tok in low for tok in ("14b", "32b", "70b"))


def _is_mid_or_large_model(model_id: str) -> bool:
    low = model_id.lower()
    return any(tok in low for tok in ("7b", "8b", "9b", "14b", "32b", "70b"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched-data Rank-1 LoRA SFT & Offline DPO baselines.")
    parser.add_argument("--m1-rl", required=True, help="Donor RLVR model (e.g. hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo)")
    parser.add_argument("--m2-base", required=True, help="Target student base model (e.g. Qwen/Qwen3-1.7B-Base)")
    parser.add_argument("--m1-revision", default=None)
    parser.add_argument("--m2-revision", default=None)
    parser.add_argument("--m1-rl-adapter", default=None, help="Optional Rank-k adapter on top of --m1-rl")
    parser.add_argument("--domain", default="math", choices=["math", "code"])
    parser.add_argument("--scale", required=True, help="Scale label for ledger (e.g. 0.6B, 1.7B, 4B, 8B)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-prefixes", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--prompt-mode", default="base", choices=["base", "instruct", "math_4shot"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--sft-lr", type=float, default=3e-4)
    parser.add_argument("--dpo-lr", type=float, default=1e-4)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--adapter-dir", default="results/adapters/offline_baselines")
    parser.add_argument("--cache-dir", default="results/evals/offline_baselines_cache")
    parser.add_argument("--output", required=True)
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tok_m2_kw: dict[str, Any] = {"trust_remote_code": True}
    if args.m2_revision is not None:
        tok_m2_kw["revision"] = args.m2_revision
    tok_m2 = AutoTokenizer.from_pretrained(args.m2_base, **tok_m2_kw)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = tok_m2.eos_token_id
    pad_id = int(tok_m2.pad_token_id)

    loader_fn = (
        load_unlabeled_code_calibration_prompts
        if args.domain == "code"
        else load_unlabeled_math_calibration_prompts
    )
    prompts = loader_fn(
        n_prompts=args.n_prefixes,
        seed=args.seed,
        prompt_mode=args.prompt_mode,
        tokenizer=tok_m2,
    )
    gen_stop = prefix_stop_strings(args.domain, args.prompt_mode)  # no ``` stop for chat-format code

    pm_suffix = f"_{args.prompt_mode}" if args.prompt_mode != "base" else ""
    tag = f"{args.scale.lower().replace('.', '')}_{args.domain}{pm_suffix}_s{args.seed}"
    chosen_cache = cache_dir / f"chosen_m1rl_{tag}.pt"
    rejected_cache = cache_dir / f"rejected_m2base_{tag}.pt"

    tracker_sft = ComputeTracker(
        run_id=f"rank1_offline_sft_{tag}",
        method="rank1_offline_sft",
        scale=args.scale,
        n_gpus=1,
    )
    tracker_dpo = ComputeTracker(
        run_id=f"rank1_offline_dpo_{tag}",
        method="rank1_offline_dpo",
        scale=args.scale,
        n_gpus=1,
    )

    # 1. Generate (or load cached) chosen rollouts y_w ~ M1_RL on the exact 256 calibration prompts
    if chosen_cache.exists():
        chosen_seqs = torch.load(chosen_cache, map_location="cpu", weights_only=False)
    else:
        with tracker_sft.stage("prefix_gen"):
            if args.m1_rl_adapter is not None:
                with MergedModelContext(
                    args.m1_rl,
                    [AdapterSpec(path=str(args.m1_rl_adapter), scale=1.0)],
                    revision=args.m1_revision,
                ) as merged_m1:
                    chosen_seqs = generate_unlabeled_prefixes_vllm(
                        merged_m1,
                        prompts,
                        seed=args.seed,
                        max_new_tokens=args.max_new_tokens,
                        temperature=1.0,
                        top_p=0.95,
                        stop=gen_stop,
                        max_num_seqs=64 if _is_large_model(args.m1_rl) else 512,
                    )
            else:
                chosen_seqs = generate_unlabeled_prefixes_vllm(
                    args.m1_rl,
                    prompts,
                    revision=args.m1_revision,
                    seed=args.seed,
                    max_new_tokens=args.max_new_tokens,
                    temperature=1.0,
                    top_p=0.95,
                    stop=gen_stop,
                    max_num_seqs=64 if _is_large_model(args.m1_rl) else 512,
                )
        torch.save(chosen_seqs, chosen_cache)
        # DPO also depends on chosen_seqs generation; record its prefix_gen cost on tracker_dpo too.
        chosen_gen_sec = float(tracker_sft.stage_seconds.get("prefix_gen", 0.0))
        if chosen_gen_sec > 0.0:
            tracker_dpo.record_stage("prefix_gen", chosen_gen_sec)
        _cleanup_gpu()

    # Retokenize chosen text with student tokenizer if vocabs differ, indexing by exact prompt_idx!
    tok_m1_kw: dict[str, Any] = {"trust_remote_code": True}
    if args.m1_revision is not None:
        tok_m1_kw["revision"] = args.m1_revision
    tok_m1 = AutoTokenizer.from_pretrained(args.m1_rl, **tok_m1_kw)
    if tok_m1.get_vocab() != tok_m2.get_vocab():
        m1_eos_raw = tok_m1.eos_token_id
        m1_eos_set = set(m1_eos_raw) if isinstance(m1_eos_raw, (list, tuple)) else ({int(m1_eos_raw)} if m1_eos_raw is not None else set())
        m2_eos_raw = tok_m2.eos_token_id
        m2_eos_id = int(m2_eos_raw[0]) if isinstance(m2_eos_raw, (list, tuple)) else (int(m2_eos_raw) if m2_eos_raw is not None else None)
        retok_chosen: list[dict[str, Any]] = []
        for idx_fallback, seq in enumerate(chosen_seqs):
            pidx = int(seq.get("prompt_idx", idx_fallback))
            prompt_str = prompts[pidx]
            gen_ids = seq["ids"][int(seq["p_len"]) :].tolist()
            ended_with_eos = bool(gen_ids) and (int(gen_ids[-1]) in m1_eos_set)
            gen_text = tok_m1.decode(gen_ids, skip_special_tokens=True)
            p_ids = tok_m2.encode(prompt_str, add_special_tokens=True)
            g_ids = tok_m2.encode(gen_text, add_special_tokens=False)
            if ended_with_eos and m2_eos_id is not None and (not g_ids or g_ids[-1] != m2_eos_id):
                g_ids.append(m2_eos_id)
            if not g_ids and m2_eos_id is not None:
                g_ids = [m2_eos_id]
            retok_chosen.append(
                {
                    "prompt_idx": pidx,
                    "ids": torch.tensor(p_ids + g_ids, dtype=torch.long),
                    "p_len": len(p_ids),
                    "g_len": len(g_ids),
                }
            )
        chosen_seqs = retok_chosen

    # 2. Generate (or load cached) rejected rollouts y_l ~ M2_base on the exact same 256 prompts
    if rejected_cache.exists():
        rejected_seqs = torch.load(rejected_cache, map_location="cpu", weights_only=False)
    else:
        with tracker_dpo.stage("prefix_gen"):
            rejected_seqs = generate_unlabeled_prefixes_vllm(
                args.m2_base,
                prompts,
                revision=args.m2_revision,
                seed=args.seed,
                max_new_tokens=args.max_new_tokens,
                temperature=1.0,
                top_p=0.95,
                stop=gen_stop,
                max_num_seqs=64 if _is_large_model(args.m2_base) else 512,
            )
        torch.save(rejected_seqs, rejected_cache)
        _cleanup_gpu()

    # Align chosen & rejected pairs strictly by prompt_idx (handles any <8-token skipped rollouts!)
    chosen_by_pidx = {int(s.get("prompt_idx", i)): s for i, s in enumerate(chosen_seqs)}
    rejected_by_pidx = {int(s.get("prompt_idx", i)): s for i, s in enumerate(rejected_seqs)}
    common_pidxs = sorted(set(chosen_by_pidx.keys()) & set(rejected_by_pidx.keys()))
    if not common_pidxs:
        raise ValueError("No overlapping prompt_idx between chosen and rejected rollouts for DPO.")
    dpo_chosen = [chosen_by_pidx[i] for i in common_pidxs]
    dpo_rejected = [rejected_by_pidx[i] for i in common_pidxs]
    print(f"[Step 15] Aligned {len(common_pidxs)} DPO (chosen, rejected) pairs by exact prompt_idx.", flush=True)

    # 3. Fit Rank-1 LoRA SFT and Rank-1 Offline DPO in ONE student model load (all base params frozen!)
    sft_pt = adapter_dir / f"rank1_sft_{tag}.pt"
    dpo_pt = adapter_dir / f"rank1_dpo_{tag}.pt"
    use_grad_ckpt = bool(args.grad_checkpointing or _is_mid_or_large_model(args.m2_base))

    student = load_text_causal_lm(
        args.m2_base, revision=args.m2_revision, device=args.device, dtype=torch.bfloat16
    )
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=1)

    sft_mb = min(args.micro_batch_size, 2) if _is_large_model(args.m2_base) else args.micro_batch_size
    dpo_mb = 1 if _is_large_model(args.m2_base) else max(1, args.micro_batch_size // 2)
    sft_summary = fit_rank1_offline_sft(
        student,
        adapters,
        chosen_seqs,
        pad_token_id=pad_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch_size=sft_mb,
        lr=args.sft_lr,
        grad_checkpointing=use_grad_ckpt,
        seed=args.seed,
        device=args.device,
        save_path=sft_pt,
        tracker=tracker_sft,
    )
    print(f"[Step 15] Rank-1 SFT fit done: {sft_summary}", flush=True)

    dpo_summary = fit_rank1_offline_dpo(
        student,
        adapters,
        dpo_chosen,
        dpo_rejected,
        pad_token_id=pad_id,
        beta=args.dpo_beta,
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch_size=dpo_mb,
        lr=args.dpo_lr,
        grad_checkpointing=use_grad_ckpt,
        seed=args.seed,
        device=args.device,
        save_path=dpo_pt,
        tracker=tracker_dpo,
    )
    print(f"[Step 15] Rank-1 DPO fit done: {dpo_summary}", flush=True)

    del student, adapters
    _cleanup_gpu()

    # Finalize compute summaries BEFORE vLLM evaluation so eval wall-clock is excluded and SFT/DPO don't overlap.
    import time as _time
    for tr in (tracker_sft, tracker_dpo):
        e2e = (
            float(tr.stage_seconds.get("prefix_gen", 0.0))
            + float(tr.stage_seconds.get("logit_cache", 0.0))
            + float(tr.stage_seconds.get("adapter_fit", 0.0))
        )
        tr._prior_wall_sec = 0.0
        tr._started_at = _time.perf_counter() - e2e
    sft_compute = tracker_sft.summary()
    dpo_compute = tracker_dpo.summary()

    # 4. Evaluate both Rank-1 baselines in ONE single-session multi-LoRA vLLM call
    variants = [
        ("rank1_offline_sft", [AdapterSpec(path=str(sft_pt), scale=1.0)]),
        ("rank1_offline_dpo", [AdapterSpec(path=str(dpo_pt), scale=1.0)]),
    ]
    eval_max_len = args.max_model_len or (
        max(3072, recommend_max_model_len(args.suites, model_id=args.m2_base)) if args.prompt_mode == "math_4shot" else None
    )
    eval_res = evaluate_variants_single_vllm_session(
        base_model=args.m2_base,
        revision=args.m2_revision,
        variants=variants,
        suites=args.suites,
        prompt_mode=args.prompt_mode,
        seed=args.seed,
        max_model_len=eval_max_len,
        max_lora_rank=8,
        max_loras=2,
        release_gpu_when_generated=True,
    )

    payload: dict[str, Any] = {
        "m1_rl": args.m1_rl,
        "m2_base": args.m2_base,
        "scale": args.scale,
        "seed": args.seed,
        "n_prefixes": args.n_prefixes,
        "n_dpo_pairs_aligned": len(common_pidxs),
        "prompt_mode": args.prompt_mode,
        "train": {
            "rank1_offline_sft": sft_summary,
            "rank1_offline_dpo": dpo_summary,
        },
        "compute": {
            "rank1_offline_sft": sft_compute,
            "rank1_offline_dpo": dpo_compute,
        },
        "variants": eval_res,
    }
    atomic_write_json(args.output, payload)
    tracker_sft.append_ledger(args.ledger)
    tracker_dpo.append_ledger(args.ledger)
    print(f"[Step 15] Saved matched-data offline Rank-1 baselines -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
