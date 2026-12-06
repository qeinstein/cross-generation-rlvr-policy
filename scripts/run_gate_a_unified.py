#!/usr/bin/env python3
"""Ultra-fast Unified Multi-Seed Gate A Runner (Steps 3 + 4 Combined in ONE Model Lifecycle).

Eliminates ALL redundant model loads, teacher reloads, duplicate Base evals, and duplicate
p=20%/p=100% Pareto runs across seeds:
  1. Loads vLLM ONCE to generate prefixes for all requested seeds (e.g. 42, 123, 456).
  2. Loads M2_base ONCE, M1_base ONCE, M1_RL ONCE to cache top-32 logits for ALL seeds.
  3. Loads M2_base ONCE to fit ALL seeds x 9 unique arms (6 factorial + 3 new Pareto points:
     p=5%, p=10%, p=40%) using 50x-faster unique-vocab lm_head + BF16 Rank-1 LoRA (~2 min total!).
  4. Starts vLLM ONCE (enable_lora=True, max_num_seqs=1024, max_model_len=2048), evaluates Base
     ONCE, and evaluates ALL adapters with mega-batched multi-suite generation + overlapped async
     CPU verification.
  5. Writes canonical per-seed Step 3 (`gate_a_factorial_{scale}_s{seed}.json`) and Step 4
     (`gate_a_pareto_{scale}_s{seed}.json`) JSON files automatically with zero duplicated compute.

Example (1.7B, all 3 seeds, Steps 3 + 4 combined):
  python3 scripts/run_gate_a_unified.py \
    --m1-base Qwen/Qwen2.5-1.5B \
    --m1-rl hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo \
    --m2-base Qwen/Qwen3-1.7B-Base \
    --scale 1.7B --seeds 42 123 456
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
from src.compiler.targets import ArmConfig, FACTORIAL_ARMS, build_target_probs, compute_shift_diagnostics
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session

EXTRA_PARETO_ARMS: tuple[ArmConfig, ...] = (
    ArmConfig("pareto_p005", shift_mode="af", mask_mode="fork", fork_frac=0.05),
    ArmConfig("pareto_p010", shift_mode="af", mask_mode="fork", fork_frac=0.10),
    ArmConfig("pareto_p040", shift_mode="af", mask_mode="fork", fork_frac=0.40),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Multi-Seed Gate A Runner (Steps 3 + 4)")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="e.g. 1.7B or 4B")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--include-pareto", action="store_true", default=True)
    parser.add_argument("--no-pareto", action="store_false", dest="include_pareto")
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--cache-batch-size", type=int, default=24)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default="auto")
    parser.add_argument("--max-loras", type=int, default=8)
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23"])
    parser.add_argument("--adapter-dir", default="artifacts/adapters/gate_a")
    parser.add_argument("--out-dir", default="results/evals")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.out_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_arms = list(FACTORIAL_ARMS) + (list(EXTRA_PARETO_ARMS) if args.include_pareto else [])

    tok = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
    shared_vocab = min(len(tok), len(tok_m1))

    # Load or initialize per-seed reports
    fact_reports: dict[int, dict] = {}
    pareto_reports: dict[int, dict] = {}
    for s in args.seeds:
        fp = out_dir / f"gate_a_factorial_{args.scale.lower()}_s{s}.json"
        if fp.exists():
            fact_reports[s] = json.loads(fp.read_text())
        else:
            fact_reports[s] = {
                "meta": {
                    "experiment": "gate_a_2x2_factorial",
                    "m1_base": args.m1_base,
                    "m1_rl": args.m1_rl,
                    "m2_base": args.m2_base,
                    "scale": args.scale,
                    "seed": s,
                    "shared_vocab": shared_vocab,
                    "n_calib": args.n_calib,
                    "rank": args.rank,
                    "suites": args.suites,
                },
                "arms": {},
            }
        pp = out_dir / f"gate_a_pareto_{args.scale.lower()}_s{s}.json"
        if pp.exists():
            pareto_reports[s] = json.loads(pp.read_text())
        else:
            pareto_reports[s] = {
                "meta": {
                    "experiment": "gate_a_pareto_sweep",
                    "m1_base": args.m1_base,
                    "m1_rl": args.m1_rl,
                    "m2_base": args.m2_base,
                    "scale": args.scale,
                    "seed": s,
                    "shared_vocab": shared_vocab,
                    "shift_mode": "af",
                    "fork_fracs": [0.05, 0.10, 0.20, 0.40, 1.00],
                    "rank": args.rank,
                    "suites": args.suites,
                },
                "points": {},
            }

    def save_seed_reports(seed: int) -> None:
        atomic_write_json(out_dir / f"gate_a_factorial_{args.scale.lower()}_s{seed}.json", fact_reports[seed])
        if args.include_pareto:
            # Mirror fork20_af -> p020 and alltok_af -> p100 with zero duplicated compute
            for src_arm, pkey, pval in (("fork20_af", "p020", 0.20), ("alltok_af", "p100", 1.00)):
                if src_arm in fact_reports[seed]["arms"]:
                    pareto_reports[seed]["points"][pkey] = {
                        **fact_reports[seed]["arms"][src_arm],
                        "fork_frac": pval,
                        "reused_from_factorial": src_arm,
                    }
            if "base_eval" in fact_reports[seed]:
                pareto_reports[seed]["base_eval"] = fact_reports[seed]["base_eval"]
            atomic_write_json(out_dir / f"gate_a_pareto_{args.scale.lower()}_s{seed}.json", pareto_reports[seed])

    # Stage 1: Build/load caches across ALL seeds using ONE model load per model!
    seqs_by_seed: dict[int, list[dict]] = {}
    cache_timing_by_seed: dict[int, dict[str, float]] = {}
    uncached_seeds: list[int] = []
    for s in args.seeds:
        cfile = adapter_dir / f"cache_{args.scale}_s{s}.pt"
        if cfile.exists():
            obj = torch.load(cfile, map_location="cpu", weights_only=False)
            seqs_by_seed[s] = obj["seqs"]
            cache_timing_by_seed[s] = obj["timing"]
        else:
            uncached_seeds.append(s)

    if uncached_seeds:
        # Generate prefixes for all uncached seeds in ONE vLLM session (splitting per seed)
        t_gen_tracker = ComputeTracker(run_id=f"gen_{args.scale}", scale=args.scale, method="prefix_gen")
        all_prompts: list[str] = []
        all_prompt_seeds: list[int] = []
        prompt_slices: list[tuple[int, int, int]] = []
        for s in uncached_seeds:
            ps = load_unlabeled_math_calibration_prompts(args.n_calib, seed=s)
            st = len(all_prompts)
            all_prompts.extend(ps)
            all_prompt_seeds.extend([s] * len(ps))
            prompt_slices.append((s, st, len(all_prompts)))

        with t_gen_tracker.stage("prefix_gen"):
            all_seqs = generate_unlabeled_prefixes_vllm(
                args.m2_base, all_prompts, seed=uncached_seeds[0], per_prompt_seeds=all_prompt_seeds
            )
        per_seed_gen_sec = round(t_gen_tracker.summary()["prefix_gen_sec"] / len(uncached_seeds), 2)

        # Exact seed attribution via prompt_idx (zero cross-seed bleed if short seqs are dropped)
        for s, st, ed in prompt_slices:
            seqs_by_seed[s] = [x for x in all_seqs if st <= x["prompt_idx"] < ed]

        # ONE load each for M2_base (kept on CPU RAM for Stage 2!), M1_base, M1_RL across ALL uncached seeds
        t_cache = ComputeTracker(run_id=f"cache_{args.scale}", scale=args.scale, method="logit_cache")
        flat_uncached = [x for s in uncached_seeds for x in seqs_by_seed[s]]
        m2_cached_cpu = None
        with t_cache.stage("logit_cache"):
            m2 = AutoModelForCausalLM.from_pretrained(
                args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
            ).to("cuda")
            cache_m2_topk_batched(
                m2, flat_uncached, shared_vocab=shared_vocab, top_k=args.top_k,
                pad_token_id=tok.pad_token_id, batch_size=args.cache_batch_size,
            )
            m2_cached_cpu = m2.to("cpu")
            del m2
            gc.collect()
            torch.cuda.empty_cache()

            cache_teacher_at_topidx_batched(
                args.m1_base, flat_uncached, key="lp_m1_base", shared_vocab=shared_vocab,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, batch_size=min(16, args.cache_batch_size),
            )
            cache_teacher_at_topidx_batched(
                args.m1_rl, flat_uncached, key="lp_m1_rl", shared_vocab=shared_vocab,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, batch_size=min(16, args.cache_batch_size),
            )

        per_seed_cache_sec = round(t_cache.summary()["logit_cache_sec"] / len(uncached_seeds), 2)
        for s in uncached_seeds:
            timing = {"prefix_gen_sec": per_seed_gen_sec, "logit_cache_sec": per_seed_cache_sec}
            cache_timing_by_seed[s] = timing
            torch.save({"seqs": seqs_by_seed[s], "timing": timing}, adapter_dir / f"cache_{args.scale}_s{s}.pt")
    else:
        m2_cached_cpu = None

    for s in args.seeds:
        fact_reports[s]["meta"]["cache_timing"] = cache_timing_by_seed[s]
        fact_reports[s]["meta"]["shift_diagnostics"] = compute_shift_diagnostics(seqs_by_seed[s])
        pareto_reports[s]["meta"]["cache_timing"] = cache_timing_by_seed[s]
        pareto_reports[s]["meta"]["shift_diagnostics"] = fact_reports[s]["meta"]["shift_diagnostics"]
        save_seed_reports(s)

    # Stage 2: Load M2_base ONCE and fit ALL missing (seed, arm) adapters (~3-5s each on H100!)
    fit_jobs: list[tuple[int, ArmConfig, Path, bool]] = []
    for s in args.seeds:
        for arm in all_arms:
            is_pareto_extra = arm.name.startswith("pareto_")
            pkey = arm.name.split("_", 1)[1] if is_pareto_extra else arm.name
            ad_path = adapter_dir / f"{args.scale}_{arm.name}_r{args.rank}_s{s}.pt"
            store = pareto_reports[s]["points"] if is_pareto_extra else fact_reports[s]["arms"]
            existing = store.get(pkey, {})
            if not existing or ("eval" not in existing and not ad_path.exists()):
                fit_jobs.append((s, arm, ad_path, is_pareto_extra))

    if fit_jobs:
        if m2_cached_cpu is not None:
            student = m2_cached_cpu.to("cuda")
            m2_cached_cpu = None
        else:
            student = AutoModelForCausalLM.from_pretrained(
                args.m2_base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
            ).to("cuda")
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.rank)

        for s, arm, ad_path, is_pareto_extra in fit_jobs:
            arm_tracker = ComputeTracker(
                run_id=f"gate_a_{args.scale}_{arm.name}_s{s}", scale=args.scale, method=arm.name
            )
            arm_tracker.record_stage("prefix_gen", cache_timing_by_seed[s]["prefix_gen_sec"])
            arm_tracker.record_stage("logit_cache", cache_timing_by_seed[s]["logit_cache_sec"])

            targets, mask_stats = build_target_probs(
                seqs_by_seed[s], shift_mode=arm.shift_mode, mask_mode=arm.mask_mode, fork_frac=arm.fork_frac, seed=s
            )
            fit_info = fit_rank_adapter_kl(
                student, adapters, seqs_by_seed[s], targets,
                shared_vocab=shared_vocab, pad_token_id=tok.pad_token_id,
                epochs=args.epochs, micro_batch_size=args.micro_batch_size, lr=args.lr,
                grad_checkpointing=args.grad_checkpointing, seed=s, save_path=ad_path, tracker=arm_tracker,
            )
            arm_tracker.append_ledger()
            entry = {
                "config": {"shift_mode": arm.shift_mode, "mask_mode": arm.mask_mode, "fork_frac": arm.fork_frac},
                "mask_stats": mask_stats,
                "compile": fit_info,
                "compute": arm_tracker.summary(),
                "adapter_path": str(ad_path),
            }
            if is_pareto_extra:
                pkey = arm.name.split("_", 1)[1]
                entry["fork_frac"] = arm.fork_frac
                pareto_reports[s]["points"][pkey] = entry
            else:
                fact_reports[s]["arms"][arm.name] = entry
            save_seed_reports(s)
            print(
                f"[Fit s{s} | {arm.name}] KL {fit_info['first_kl']:.4f}->{fit_info['last_kl']:.4f} | "
                f"fit={entry['compute']['adapter_fit_sec']}s | e2e={entry['compute']['offline_e2e_sec']}s",
                flush=True,
            )

        del student, adapters
        gc.collect()
        torch.cuda.empty_cache()

    # Stage 3: ONE persistent vLLM session for Base (evaluated ONCE!) + ALL seeds x ALL adapters
    pending_variants: list[tuple[str, list[AdapterSpec], int]] = []
    any_base = next((fact_reports[s]["base_eval"] for s in args.seeds if "base_eval" in fact_reports[s]), None)
    if any_base is None:
        pending_variants.append(("__base__", [], args.seeds[0]))
    else:
        for s in args.seeds:
            fact_reports[s]["base_eval"] = any_base
            save_seed_reports(s)

    variant_meta: dict[str, tuple[int, str, bool]] = {}
    for s in args.seeds:
        for arm in all_arms:
            is_pareto_extra = arm.name.startswith("pareto_")
            pkey = arm.name.split("_", 1)[1] if is_pareto_extra else arm.name
            store = pareto_reports[s]["points"] if is_pareto_extra else fact_reports[s]["arms"]
            entry = store[pkey]
            if "eval" not in entry:
                vname = f"s{s}_{arm.name}"
                variant_meta[vname] = (s, pkey, is_pareto_extra)
                pending_variants.append((vname, [AdapterSpec(path=entry["adapter_path"], scale=1.0)], s))

    if pending_variants:
        def _on_done(vname: str, v_bench: dict) -> None:
            if vname == "__base__":
                for s in args.seeds:
                    fact_reports[s]["base_eval"] = v_bench
                    save_seed_reports(s)
            else:
                s, pkey, is_pareto_extra = variant_meta[vname]
                if is_pareto_extra:
                    pareto_reports[s]["points"][pkey]["eval"] = v_bench
                else:
                    fact_reports[s]["arms"][pkey]["eval"] = v_bench
                save_seed_reports(s)

        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            variants=pending_variants,
            suites=args.suites,
            seed=args.seeds[0],
            max_lora_rank=max(32, args.rank),
            max_loras=args.max_loras,
            kv_cache_dtype=args.kv_cache_dtype,
            on_variant_done=_on_done,
        )


if __name__ == "__main__":
    main()
