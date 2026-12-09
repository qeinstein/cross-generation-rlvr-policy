#!/usr/bin/env python3
"""Gate B — Steps 6-8: Tokenizer Invariance Audit & Cross-Tokenizer Offline Fork Compilation CLI.

Supports:
  - Step 6 (`--audit-only`): Measures UTF-8 byte-boundary alignment and shared top-K mass
    on top-20% forks vs. routine 80% tokens across disjoint tokenizers.
  - Steps 7-8 (full run): Runs Variant A (Shared-Support) and/or Variant B (Offline BPM)
    for both `af` (absorption-filtered) and `raw_rl` (fork-anchored) on cross-lab / cross-arch
    pairs (e.g. Qwen2.5-14B-SimpleRL -> Llama-3.1-8B-Base or -> Qwen3.5-9B-Base).

Example:
  python3 scripts/run_gate_b_cross_tokenizer.py \
    --m1-base Qwen/Qwen2.5-14B \
    --m1-rl hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo \
    --m2-base Qwen/Qwen3.5-9B-Base \
    --scale 9B_qwen35 --seed 42 \
    --output results/evals/gate_b_14b_to_qwen35_9b_s42.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.cross_tokenizer import (
    audit_tokenizer_invariance,
    build_cross_tokenizer_targets,
    cache_cross_tokenizer_teacher_on_forks,
)
from src.compiler.offline_compiler import (
    cache_m2_topk_batched,
    fit_rank_adapter_kl,
    generate_unlabeled_prefixes_vllm,
    load_text_causal_lm,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import attach_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate B: Cross-Tokenizer Fork Audit & Offline Compiler")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="Label e.g. 8B_llama31 or 9B_qwen35")
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--fork-frac", type=float, default=0.20)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--use-bpm", action="store_true", help="Enable Variant B Offline Byte-Prefix Marginalization")
    parser.add_argument("--shift-modes", nargs="+", choices=["af", "raw_rl"], default=["af", "raw_rl"])
    parser.add_argument("--audit-only", action="store_true", help="Only run Step 6 tokenizer-invariance audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--adapter-dir", default="artifacts/adapters/gate_b")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    out_file = Path(args.output)
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    variant_tag = "bpm" if args.use_bpm else "shared_support"
    cache_file = adapter_dir / f"ct_cache_{args.scale}_{variant_tag}_s{args.seed}.pt"

    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "meta": {
                "experiment": "gate_b_cross_tokenizer",
                "m1_base": args.m1_base,
                "m1_rl": args.m1_rl,
                "m2_base": args.m2_base,
                "scale": args.scale,
                "variant": variant_tag,
                "seed": args.seed,
                "n_calib": args.n_calib,
                "top_k": args.top_k,
                "fork_frac": args.fork_frac,
                "rank": args.rank,
                "suites": args.suites,
            },
            "variants": {},
        }

    tok_stu = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    tok_tea = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
    if tok_stu.pad_token_id is None:
        tok_stu.pad_token_id = tok_stu.eos_token_id
    stu_vocab = len(tok_stu)

    # Step 6A: Generate student prefixes + cache M2_base top-K & entropy
    if cache_file.exists():
        print(f"[Gate B] Loading cached cross-tokenizer buffer from {cache_file}", flush=True)
        obj = torch.load(cache_file, map_location="cpu", weights_only=False)
        seqs = obj["seqs"]
        cache_timing = obj["timing"]
    else:
        tracker = ComputeTracker(
            run_id=f"gate_b_cache_{args.scale}_{variant_tag}_s{args.seed}",
            scale=args.scale,
            method=f"ct_cache_{variant_tag}",
        )
        prompts = load_unlabeled_math_calibration_prompts(args.n_calib, seed=args.seed)
        with tracker.stage("prefix_gen"):
            seqs = generate_unlabeled_prefixes_vllm(
                args.m2_base, prompts, seed=args.seed, gpu_memory_utilization=args.gpu_mem_util
            )

        with tracker.stage("logit_cache"):
            m2 = load_text_causal_lm(args.m2_base, device="cuda")
            cache_m2_topk_batched(
                m2, seqs, shared_vocab=stu_vocab, top_k=args.top_k,
                pad_token_id=tok_stu.pad_token_id, batch_size=args.cache_batch_size,
            )
            del m2
            gc.collect()
            torch.cuda.empty_cache()

        # Step 6B: Run tokenizer-invariance audit before loading teachers
        inv_audit = audit_tokenizer_invariance(seqs, tok_stu, tok_tea, fork_frac=args.fork_frac)
        report["tokenizer_invariance_audit"] = inv_audit
        atomic_write_json(out_file, report)
        print(f"[Step 6 Audit] {json.dumps(inv_audit)}", flush=True)

        if args.audit_only:
            return

        with tracker.stage("logit_cache"):
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_base, seqs, tok_stu, tok_tea,
                key="lp_m1_base", fork_frac=args.fork_frac, use_bpm=args.use_bpm,
            )
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_rl, seqs, tok_stu, tok_tea,
                key="lp_m1_rl", fork_frac=args.fork_frac, use_bpm=args.use_bpm,
            )

        cs = tracker.summary()
        cache_timing = {"prefix_gen_sec": cs["prefix_gen_sec"], "logit_cache_sec": cs["logit_cache_sec"]}
        torch.save({"seqs": seqs, "timing": cache_timing}, cache_file)

    if "tokenizer_invariance_audit" not in report:
        report["tokenizer_invariance_audit"] = audit_tokenizer_invariance(
            seqs, tok_stu, tok_tea, fork_frac=args.fork_frac
        )
    report["meta"]["cache_timing"] = cache_timing
    atomic_write_json(out_file, report)

    if args.audit_only:
        return

    # Steps 7-8: Fit Rank-r adapters for each shift_mode (af vs raw_rl)
    modes_to_fit = []
    for sm in args.shift_modes:
        vname = f"ct_{variant_tag}_{sm}"
        ad_path = adapter_dir / f"{args.scale}_{vname}_r{args.rank}_s{args.seed}.pt"
        existing = report["variants"].get(vname, {})
        if not existing or ("eval" not in existing and not ad_path.exists()):
            modes_to_fit.append((sm, vname, ad_path))

    if modes_to_fit:
        student = load_text_causal_lm(args.m2_base, device="cuda")
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.rank)

        for sm, vname, ad_path in modes_to_fit:
            v_tracker = ComputeTracker(
                run_id=f"gate_b_{args.scale}_{vname}_s{args.seed}",
                scale=args.scale,
                method=vname,
            )
            v_tracker.record_stage("prefix_gen", cache_timing["prefix_gen_sec"])
            v_tracker.record_stage("logit_cache", cache_timing["logit_cache_sec"])

            targets, ct_stats = build_cross_tokenizer_targets(
                seqs, shift_mode=sm, fork_frac=args.fork_frac
            )
            fit_info = fit_rank_adapter_kl(
                student,
                adapters,
                seqs,
                targets,
                shared_vocab=stu_vocab,
                pad_token_id=tok_stu.pad_token_id,
                epochs=args.epochs,
                micro_batch_size=args.micro_batch_size,
                lr=args.lr,
                eta_min=1e-5,
                grad_checkpointing=args.grad_checkpointing,
                seed=args.seed,
                save_path=ad_path,
                tracker=v_tracker,
                auto_lr=True,
                warmup_frac=0.10,
                restore_best_epoch=True,
            )
            v_tracker.append_ledger()
            report["variants"][vname] = {
                "shift_mode": sm,
                "ct_stats": ct_stats,
                "compile": fit_info,
                "compute": v_tracker.summary(),
                "adapter_path": str(ad_path),
            }
            atomic_write_json(out_file, report)

        del student, adapters
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_eval:
        return

    pending_variants: list[tuple[str, list[AdapterSpec]]] = []
    if "base_eval" not in report:
        pending_variants.append(("__base__", []))
    for sm in args.shift_modes:
        vname = f"ct_{variant_tag}_{sm}"
        entry = report["variants"][vname]
        if "eval" not in entry:
            pending_variants.append((vname, [AdapterSpec(path=entry["adapter_path"], scale=1.0)]))

    if pending_variants:
        def _save_ct(vname: str, v_bench: dict) -> None:
            if vname == "__base__":
                report["base_eval"] = v_bench
            else:
                report["variants"][vname]["eval"] = v_bench
            atomic_write_json(out_file, report)

        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            variants=pending_variants,
            suites=args.suites,
            seed=args.seed,
            max_lora_rank=max(32, args.rank),
            gpu_memory_utilization=args.gpu_mem_util,
            on_variant_done=_save_ct,
        )


if __name__ == "__main__":
    main()
