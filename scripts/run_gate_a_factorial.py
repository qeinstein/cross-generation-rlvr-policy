#!/usr/bin/env python3
"""Gate A — Step 3: 2x2 Causal Factorial + Two Negative Controls CLI.

Runs all 6 paired arms on the exact same cached 256 unlabeled student prefixes:
  1. alltok_raw_rl   (100% tokens + raw Delta_RL)
  2. alltok_af       (100% tokens + Delta_AF)
  3. fork20_raw_rl   (top-20% forks + raw Delta_RL)
  4. fork20_af       (top-20% forks + Delta_AF)
  5. random20_af     (equal-budget random 20% + Delta_AF)
  6. routine80_af    (bottom-80% routine shifted, top-20% forks anchored + Delta_AF)

Example (H100 80GB):
  python3 scripts/run_gate_a_factorial.py \
    --m1-base Qwen/Qwen2.5-1.5B \
    --m1-rl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo \
    --m2-base Qwen/Qwen3-1.7B-Base \
    --scale 1.7B --seed 42 \
    --output results/evals/gate_a_factorial_17b_s42.json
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

from src.compiler.offline_compiler import (
    cache_m2_topk_batched,
    cache_teacher_at_topidx_batched,
    fit_rank_adapter_kl,
    generate_unlabeled_prefixes_vllm,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import attach_rank_adapters
from src.compiler.targets import FACTORIAL_ARMS, build_target_probs, compute_shift_diagnostics
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate A: 2x2 Causal Factorial + Negative Controls")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="Human-readable student scale (e.g. 1.7B, 4B)")
    parser.add_argument("--shared-vocab", type=int, default=None, help="Auto-detected from tokenizers if omitted")
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-checkpointing", action="store_true", help="Enable grad checkpointing (recommended for 8B-14B)")
    parser.add_argument("--cache-batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--arms", nargs="*", default=None, help="Subset of arm names to run (default: all 6)")
    parser.add_argument("--cache-path", default=None, help="Optional .pt path to save/reuse prefix+logit cache")
    parser.add_argument("--adapter-dir", default="artifacts/adapters/gate_a")
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-eval", action="store_true", help="Only compile & save adapters without vLLM eval")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_file = Path(args.output)
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cache_file = Path(args.cache_path) if args.cache_path else (adapter_dir / f"cache_{args.scale}_s{args.seed}.pt")

    selected_arms = [a for a in FACTORIAL_ARMS if (args.arms is None or a.name in args.arms)]
    if not selected_arms:
        raise ValueError(f"No matching arms for {args.arms}")

    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "meta": {
                "experiment": "gate_a_2x2_factorial",
                "m1_base": args.m1_base,
                "m1_rl": args.m1_rl,
                "m2_base": args.m2_base,
                "scale": args.scale,
                "seed": args.seed,
                "n_calib": args.n_calib,
                "top_k": args.top_k,
                "rank": args.rank,
                "suites": args.suites,
            },
            "arms": {},
        }

    shared_tracker = ComputeTracker(
        run_id=f"gate_a_cache_{args.scale}_s{args.seed}",
        scale=args.scale,
        method="gate_a_shared_cache",
    )

    tok = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if args.shared_vocab is None:
        tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
        shared_vocab = min(len(tok), len(tok_m1))
    else:
        shared_vocab = int(args.shared_vocab)
    report["meta"]["shared_vocab"] = shared_vocab

    # Step A: Build or reuse the exact shared prefix + top-K logit cache once
    if cache_file.exists():
        print(f"[Gate A] Loading cached prefixes & logits from {cache_file}", flush=True)
        cache_obj = torch.load(cache_file, map_location="cpu", weights_only=False)
        seqs = cache_obj["seqs"]
        cache_timing = cache_obj["timing"]
    else:
        prompts = load_unlabeled_math_calibration_prompts(args.n_calib, seed=args.seed)
        with shared_tracker.stage("prefix_gen"):
            seqs = generate_unlabeled_prefixes_vllm(args.m2_base, prompts, seed=args.seed)

        with shared_tracker.stage("logit_cache"):
            m2 = AutoModelForCausalLM.from_pretrained(
                args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
            ).to("cuda")
            cache_m2_topk_batched(
                m2,
                seqs,
                shared_vocab=shared_vocab,
                top_k=args.top_k,
                pad_token_id=tok.pad_token_id,
                batch_size=args.cache_batch_size,
            )
            del m2
            gc.collect()
            torch.cuda.empty_cache()

            cache_teacher_at_topidx_batched(
                args.m1_base,
                seqs,
                key="lp_m1_base",
                shared_vocab=shared_vocab,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                batch_size=args.cache_batch_size,
            )
            cache_teacher_at_topidx_batched(
                args.m1_rl,
                seqs,
                key="lp_m1_rl",
                shared_vocab=shared_vocab,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                batch_size=args.cache_batch_size,
            )

        cache_summary = shared_tracker.summary()
        cache_timing = {
            "prefix_gen_sec": cache_summary["prefix_gen_sec"],
            "logit_cache_sec": cache_summary["logit_cache_sec"],
        }
        torch.save({"seqs": seqs, "timing": cache_timing}, cache_file)

    report["meta"]["cache_timing"] = cache_timing
    report["meta"]["shift_diagnostics"] = compute_shift_diagnostics(seqs)
    atomic_write_json(out_file, report)

    # Step B: Fit all missing factorial arms on a single loaded student instance
    arms_to_fit = []
    for arm in selected_arms:
        ad_path = adapter_dir / f"{args.scale}_{arm.name}_r{args.rank}_s{args.seed}.pt"
        existing = report["arms"].get(arm.name, {})
        if not existing or ("eval" not in existing and not ad_path.exists()):
            arms_to_fit.append((arm, ad_path))

    if arms_to_fit:
        student = AutoModelForCausalLM.from_pretrained(
            args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to("cuda")
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.rank)

        for arm, ad_path in arms_to_fit:
            arm_tracker = ComputeTracker(
                run_id=f"gate_a_{args.scale}_{arm.name}_s{args.seed}",
                scale=args.scale,
                method=arm.name,
            )
            arm_tracker.record_stage("prefix_gen", cache_timing["prefix_gen_sec"])
            arm_tracker.record_stage("logit_cache", cache_timing["logit_cache_sec"])

            targets, mask_stats = build_target_probs(
                seqs,
                shift_mode=arm.shift_mode,
                mask_mode=arm.mask_mode,
                fork_frac=arm.fork_frac,
                seed=args.seed,
            )
            fit_info = fit_rank_adapter_kl(
                student,
                adapters,
                seqs,
                targets,
                shared_vocab=shared_vocab,
                pad_token_id=tok.pad_token_id,
                epochs=args.epochs,
                micro_batch_size=args.micro_batch_size,
                lr=args.lr,
                grad_checkpointing=args.grad_checkpointing,
                seed=args.seed,
                save_path=ad_path,
                tracker=arm_tracker,
            )
            arm_tracker.append_ledger()
            report["arms"][arm.name] = {
                "config": {
                    "shift_mode": arm.shift_mode,
                    "mask_mode": arm.mask_mode,
                    "fork_frac": arm.fork_frac,
                },
                "mask_stats": mask_stats,
                "compile": fit_info,
                "compute": arm_tracker.summary(),
                "adapter_path": str(ad_path),
            }
            atomic_write_json(out_file, report)
            print(
                f"[Fit {arm.name}] KL {fit_info['first_kl']:.4f} -> {fit_info['last_kl']:.4f} | "
                f"fit={report['arms'][arm.name]['compute']['adapter_fit_sec']}s | "
                f"e2e={report['arms'][arm.name]['compute']['offline_e2e_sec']}s",
                flush=True,
            )

        del student, adapters
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_eval:
        return

    # Step C: Evaluate Base + all pending arms in ONE persistent vLLM session via native LoRA hot-swap!
    pending_variants: list[tuple[str, list[AdapterSpec]]] = []
    if "base_eval" not in report:
        pending_variants.append(("__base__", []))
    for arm in selected_arms:
        arm_entry = report["arms"][arm.name]
        if "eval" not in arm_entry:
            pending_variants.append((arm.name, [AdapterSpec(path=arm_entry["adapter_path"], scale=1.0)]))

    if pending_variants:
        def _save_variant(vname: str, v_bench: dict) -> None:
            if vname == "__base__":
                report["base_eval"] = v_bench
            else:
                report["arms"][vname]["eval"] = v_bench
            atomic_write_json(out_file, report)

        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            variants=pending_variants,
            suites=args.suites,
            seed=args.seed,
            max_lora_rank=max(32, args.rank),
            on_variant_done=_save_variant,
        )


if __name__ == "__main__":
    main()
