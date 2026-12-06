#!/usr/bin/env python3
"""Gate A — Step 4: Pass@1 vs. Pass@64 Pareto Frontier Sweep CLI.

Sweeps fork-token budget p in {5%, 10%, 20%, 40%, 100%} using Delta_AF on the exact same
cached 256 unlabeled student prefixes from Step 3, evaluating MATH-500 (N=500, avg@8/Pass@8)
and AMC23 (N=40, k=64 -> Pass@64) to map the Pass@1-Pass@64 Pareto frontier.

Example (reusing Step 3's cache):
  python3 scripts/run_gate_a_pareto.py \
    --m1-base Qwen/Qwen2.5-1.5B \
    --m1-rl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo \
    --m2-base Qwen/Qwen3-1.7B-Base \
    --scale 1.7B --seed 42 \
    --cache-path artifacts/adapters/gate_a/cache_1.7B_s42.pt \
    --output results/evals/gate_a_pareto_17b_s42.json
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
from src.compiler.targets import build_target_probs, compute_shift_diagnostics
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate A Step 4: Fork-Budget Pass@1 vs Pass@64 Pareto Sweep")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--fork-fracs", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.40, 1.00])
    parser.add_argument("--shift-mode", choices=["af", "raw_rl"], default="af")
    parser.add_argument("--shared-vocab", type=int, default=None)
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--cache-path", default=None)
    parser.add_argument("--adapter-dir", default="artifacts/adapters/gate_a_pareto")
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_file = Path(args.output)
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cache_file = Path(args.cache_path) if args.cache_path else (adapter_dir / f"cache_{args.scale}_s{args.seed}.pt")

    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "meta": {
                "experiment": "gate_a_pareto_sweep",
                "m1_base": args.m1_base,
                "m1_rl": args.m1_rl,
                "m2_base": args.m2_base,
                "scale": args.scale,
                "seed": args.seed,
                "shift_mode": args.shift_mode,
                "fork_fracs": args.fork_fracs,
                "rank": args.rank,
                "suites": args.suites,
            },
            "points": {},
        }

    tok = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if args.shared_vocab is None:
        tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
        shared_vocab = min(len(tok), len(tok_m1))
    else:
        shared_vocab = int(args.shared_vocab)
    report["meta"]["shared_vocab"] = shared_vocab

    if cache_file.exists():
        print(f"[Pareto] Reusing cached prefixes & logits from {cache_file}", flush=True)
        cache_obj = torch.load(cache_file, map_location="cpu", weights_only=False)
        seqs = cache_obj["seqs"]
        cache_timing = cache_obj["timing"]
    else:
        shared_tracker = ComputeTracker(
            run_id=f"pareto_cache_{args.scale}_s{args.seed}",
            scale=args.scale,
            method="pareto_shared_cache",
        )
        prompts = load_unlabeled_math_calibration_prompts(args.n_calib, seed=args.seed)
        with shared_tracker.stage("prefix_gen"):
            seqs = generate_unlabeled_prefixes_vllm(args.m2_base, prompts, seed=args.seed)

        with shared_tracker.stage("logit_cache"):
            m2 = AutoModelForCausalLM.from_pretrained(
                args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
            ).to("cuda")
            cache_m2_topk_batched(
                m2, seqs, shared_vocab=shared_vocab, top_k=args.top_k,
                pad_token_id=tok.pad_token_id, batch_size=args.cache_batch_size,
            )
            del m2
            gc.collect()
            torch.cuda.empty_cache()

            cache_teacher_at_topidx_batched(
                args.m1_base, seqs, key="lp_m1_base", shared_vocab=shared_vocab,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, batch_size=args.cache_batch_size,
            )
            cache_teacher_at_topidx_batched(
                args.m1_rl, seqs, key="lp_m1_rl", shared_vocab=shared_vocab,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, batch_size=args.cache_batch_size,
            )

        cs = shared_tracker.summary()
        cache_timing = {"prefix_gen_sec": cs["prefix_gen_sec"], "logit_cache_sec": cs["logit_cache_sec"]}
        torch.save({"seqs": seqs, "timing": cache_timing}, cache_file)

    report["meta"]["cache_timing"] = cache_timing
    report["meta"]["shift_diagnostics"] = compute_shift_diagnostics(seqs)
    atomic_write_json(out_file, report)

    points_to_fit = []
    for p in args.fork_fracs:
        key = f"p{int(round(p * 100)):03d}"
        ad_path = adapter_dir / f"{args.scale}_{args.shift_mode}_{key}_r{args.rank}_s{args.seed}.pt"
        existing = report["points"].get(key, {})
        if not existing or ("eval" not in existing and not ad_path.exists()):
            points_to_fit.append((key, p, ad_path))

    if points_to_fit:
        student = AutoModelForCausalLM.from_pretrained(
            args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to("cuda")
        for param in student.parameters():
            param.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.rank)

        for key, p, ad_path in points_to_fit:
            mask_mode = "alltok" if p >= 1.0 else "fork"
            pt_tracker = ComputeTracker(
                run_id=f"pareto_{args.scale}_{key}_s{args.seed}",
                scale=args.scale,
                method=f"pareto_{args.shift_mode}_{key}",
            )
            pt_tracker.record_stage("prefix_gen", cache_timing["prefix_gen_sec"])
            pt_tracker.record_stage("logit_cache", cache_timing["logit_cache_sec"])

            targets, mask_stats = build_target_probs(
                seqs, shift_mode=args.shift_mode, mask_mode=mask_mode, fork_frac=p, seed=args.seed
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
                tracker=pt_tracker,
            )
            pt_tracker.append_ledger()
            report["points"][key] = {
                "fork_frac": p,
                "mask_mode": mask_mode,
                "mask_stats": mask_stats,
                "compile": fit_info,
                "compute": pt_tracker.summary(),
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
    for p in args.fork_fracs:
        key = f"p{int(round(p * 100)):03d}"
        entry = report["points"][key]
        if "eval" not in entry:
            pending_variants.append((key, [AdapterSpec(path=entry["adapter_path"], scale=1.0)]))

    if pending_variants:
        def _save_pt(vname: str, v_bench: dict) -> None:
            if vname == "__base__":
                report["base_eval"] = v_bench
            else:
                report["points"][vname]["eval"] = v_bench
            atomic_write_json(out_file, report)

        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            variants=pending_variants,
            suites=args.suites,
            seed=args.seed,
            max_lora_rank=max(32, args.rank),
            on_variant_done=_save_pt,
        )


if __name__ == "__main__":
    main()
