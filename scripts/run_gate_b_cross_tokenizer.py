#!/usr/bin/env python3
"""Gate B — Steps 6-8: Tokenizer Invariance Audit & Cross-Tokenizer Offline Fork Compilation CLI.

Supports:
  - Step 6 (`--audit-only`): Measures UTF-8 byte-boundary alignment and shared top-K mass
    on top-20% forks vs. routine 80% tokens across disjoint tokenizers.
  - Steps 7-8 (full run): Runs Variant A (Shared-Support) and/or Variant B (KV-cached Offline BPM)
    with Step 5's locked zero-tuning ForkCompile-Default recipe (automatic 1R vs 2R Proximal Moving
    Anchor triggered by Proposition-2 Step-0 `median(|Delta_RL|_fork) < tau_delta = 0.25`, pure Rank-1
    r=1, alpha=1.0, muP+KL_0 auto-LR, 10% warmup, cosine decay, best-epoch restoration) and exact
    MergedModelContext auto-selection for hybrid/VLM models like Qwen3.5-9B-Base.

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
import shutil
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.cross_tokenizer import (
    audit_tokenizer_invariance,
    build_cross_tokenizer_round2_proximal_targets,
    build_cross_tokenizer_targets,
    cache_cross_tokenizer_teacher_on_forks,
    compute_cross_tokenizer_shift_diagnostics,
)
from src.compiler.default_recipe import DEFAULT_CONFIG, should_run_round2
from src.compiler.offline_compiler import (
    cache_m2_topk_batched,
    cache_student_at_topidx_batched,
    fit_rank_adapter_kl,
    generate_unlabeled_prefixes_vllm,
    load_text_causal_lm,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters, save_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.gpu_profile import recommend_compile_limits
from src.eval_harness.model_loader import (
    AdapterSpec,
    MergedModelContext,
    export_adapters_as_peft_dir,
    should_prefer_merged_vllm,
)
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session, recommend_max_model_len


def _generate_r2_prefixes(
    base_model: str,
    r1_adapter_pt: Path,
    prompts_r2: list[str],
    *,
    seed: int,
    rank: int,
    gpu_mem_util: float,
) -> list[dict]:
    """Generate Round-2 prefixes P_2 ~ pi_1 using fast vLLM LoRA or exact MergedModelContext for hybrid/VLMs."""
    if should_prefer_merged_vllm(base_model):
        with MergedModelContext(base_model, [AdapterSpec(path=str(r1_adapter_pt), scale=1.0)]) as merged_dir:
            return generate_unlabeled_prefixes_vllm(
                merged_dir,
                prompts_r2,
                seed=seed,
                gpu_memory_utilization=gpu_mem_util,
            )

    peft_tmp = Path(tempfile.mkdtemp(prefix="ct_r1_peft_"))
    try:
        r1_peft_dir, _ = export_adapters_as_peft_dir(
            [AdapterSpec(path=str(r1_adapter_pt), scale=1.0)],
            peft_tmp / "peft",
        )
        return generate_unlabeled_prefixes_vllm(
            base_model,
            prompts_r2,
            seed=seed,
            gpu_memory_utilization=gpu_mem_util,
            lora_path=r1_peft_dir,
            max_lora_rank=max(8, rank),
        )
    finally:
        shutil.rmtree(peft_tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate B: Cross-Tokenizer Fork Audit & Offline Compiler")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m1-revision", default=None)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--prompt-mode", default="base", choices=["base", "math_4shot"])
    parser.add_argument("--scale", required=True, help="Label e.g. 8B_llama31 or 9B_qwen35")
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--n-calib-r2", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--fork-frac", type=float, default=DEFAULT_CONFIG.fork_frac)
    parser.add_argument("--rank", type=int, default=DEFAULT_CONFIG.rank)
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.epochs_r1)
    parser.add_argument("--epochs-r2", type=int, default=DEFAULT_CONFIG.epochs_r2)
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG.base_lr)
    parser.add_argument("--tau-delta", type=float, default=DEFAULT_CONFIG.tau_delta)
    parser.add_argument("--auto-round2", dest="auto_round2", action="store_true", default=True)
    parser.add_argument("--no-auto-round2", dest="auto_round2", action="store_false")
    parser.add_argument("--force-round2", action="store_true")
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--use-bpm", action="store_true", help="Enable Variant B Offline Byte-Prefix Marginalization")
    parser.add_argument("--shift-modes", nargs="+", choices=["af", "raw_rl"], default=["raw_rl"])
    parser.add_argument("--reuse-step6-cache", default=None, help="Optional Step-6 student prefix/topk .pt cache")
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
                "n_calib_r2": args.n_calib_r2,
                "top_k": args.top_k,
                "fork_frac": args.fork_frac,
                "rank": args.rank,
                "tau_delta": args.tau_delta,
                "auto_round2": args.auto_round2,
                "suites": args.suites,
            },
            "variants": {},
        }

    tok_stu = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    tok_tea_kw = {"trust_remote_code": True}
    if args.m1_revision is not None:
        tok_tea_kw["revision"] = args.m1_revision
    tok_tea = AutoTokenizer.from_pretrained(args.m1_base, **tok_tea_kw)
    if tok_stu.pad_token_id is None:
        tok_stu.pad_token_id = tok_stu.eos_token_id
    stu_vocab = len(tok_stu)

    lim = recommend_compile_limits(
        args.m1_base,
        args.m2_base,
        requested_micro_bs=args.micro_batch_size,
        requested_cache_bs=args.cache_batch_size,
        requested_grad_ckpt=args.grad_checkpointing,
    )
    eff_cache_bs_m2 = int(lim["cache_bs_m2"])
    eff_cache_bs_m1 = int(lim["cache_bs_m1"])
    eff_micro_bs = int(lim["micro_bs"])
    eff_grad_ckpt = bool(lim["grad_ckpt"])

    _prompt_pool: list[str] | None = None

    def _get_prompt_pool() -> list[str]:
        nonlocal _prompt_pool
        if _prompt_pool is None:
            _prompt_pool = load_unlabeled_math_calibration_prompts(
                args.n_calib + args.n_calib_r2, seed=args.seed, prompt_mode=args.prompt_mode, tokenizer=tok_stu
            )
        return _prompt_pool

    # Round-1 buffer: generate or load student prefixes + cache M2_base top-K & teachers on forks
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
        if args.reuse_step6_cache and Path(args.reuse_step6_cache).exists():
            print(f"[Gate B] Reusing student prefix/M2 cache from {args.reuse_step6_cache}", flush=True)
            s6_obj = torch.load(args.reuse_step6_cache, map_location="cpu", weights_only=False)
            seqs = s6_obj["seqs"]
            s6_t = s6_obj.get("timing", {})
            if s6_t.get("prefix_gen_sec", 0.0) > 0:
                tracker.record_stage("prefix_gen", float(s6_t["prefix_gen_sec"]))
            m2_cache_sec = float(s6_t.get("m2_logit_cache_sec", s6_t.get("logit_cache_sec", 0.0)))
            if m2_cache_sec > 0:
                tracker.record_stage("logit_cache", m2_cache_sec)
        else:
            with tracker.stage("prefix_gen"):
                prompts_r1 = _get_prompt_pool()[: args.n_calib]
                seqs = generate_unlabeled_prefixes_vllm(
                    args.m2_base, prompts_r1, seed=args.seed, gpu_memory_utilization=args.gpu_mem_util
                )

            with tracker.stage("logit_cache"):
                m2 = load_text_causal_lm(args.m2_base, device="cuda")
                cache_m2_topk_batched(
                    m2,
                    seqs,
                    shared_vocab=stu_vocab,
                    top_k=args.top_k,
                    pad_token_id=tok_stu.pad_token_id,
                    batch_size=eff_cache_bs_m2,
                )
                del m2
                gc.collect()
                torch.cuda.empty_cache()
            m2_cache_sec = float(tracker.summary()["logit_cache_sec"])

        inv_audit = audit_tokenizer_invariance(seqs, tok_stu, tok_tea, fork_frac=args.fork_frac)
        report["tokenizer_invariance_audit"] = inv_audit
        atomic_write_json(out_file, report)
        print(f"[Step 6 Audit] {json.dumps(inv_audit)}", flush=True)

        if args.audit_only:
            return

        with tracker.stage("logit_cache"):
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_base,
                seqs,
                tok_stu,
                tok_tea,
                key="lp_m1_base",
                revision=args.m1_revision,
                fork_frac=args.fork_frac,
                use_bpm=args.use_bpm,
                batch_size=eff_cache_bs_m1,
            )
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_rl,
                seqs,
                tok_stu,
                tok_tea,
                key="lp_m1_rl",
                fork_frac=args.fork_frac,
                use_bpm=args.use_bpm,
                batch_size=eff_cache_bs_m1,
            )

        cs = tracker.summary()
        cache_timing = {
            "prefix_gen_sec": cs["prefix_gen_sec"],
            "m2_logit_cache_sec": m2_cache_sec,
            "logit_cache_sec": cs["logit_cache_sec"],
        }
        torch.save({"seqs": seqs, "timing": cache_timing}, cache_file)

    if "tokenizer_invariance_audit" not in report:
        report["tokenizer_invariance_audit"] = audit_tokenizer_invariance(
            seqs, tok_stu, tok_tea, fork_frac=args.fork_frac, use_cached_alignment=True
        )

    ct_diag = compute_cross_tokenizer_shift_diagnostics(seqs, fork_frac=args.fork_frac)
    auto_r2 = should_run_round2(ct_diag, tau_delta=args.tau_delta)
    run_r2 = True if args.force_round2 else (auto_r2 if args.auto_round2 else False)
    report["shift_diagnostics"] = ct_diag
    report["meta"]["cache_timing"] = cache_timing
    report["meta"]["auto_triggered_round2"] = auto_r2
    report["meta"]["rounds_planned"] = 2 if run_r2 else 1
    atomic_write_json(out_file, report)
    print(
        f"[Gate B Step-0 Diag] med_abs_delta_rl_forks={ct_diag['median_abs_delta_rl_forks']:.5f} "
        f"(tau={args.tau_delta}) -> auto_r2={auto_r2}, run_r2={run_r2}",
        flush=True,
    )

    if args.audit_only:
        return

    # Steps 7-8: Fit pure Rank-r adapters for each shift_mode (1R or automatic 2R Proximal Moving Anchor)
    modes_to_fit = []
    for sm in args.shift_modes:
        vname = f"ct_{variant_tag}_{sm}"
        ad_path = adapter_dir / f"{args.scale}_{vname}_r{args.rank}_s{args.seed}.pt"
        existing = report["variants"].get(vname, {})
        if not existing or ("eval" not in existing and not ad_path.exists()):
            modes_to_fit.append((sm, vname, ad_path))

    for sm, vname, ad_path in modes_to_fit:
        v_tracker = ComputeTracker(
            run_id=f"gate_b_{args.scale}_{vname}_s{args.seed}",
            scale=args.scale,
            method=vname,
        )
        v_tracker.record_stage("prefix_gen", cache_timing["prefix_gen_sec"])
        v_tracker.record_stage("logit_cache", cache_timing["logit_cache_sec"])

        student = load_text_causal_lm(args.m2_base, device="cuda")
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.rank)

        targets_r1, ct_stats_r1 = build_cross_tokenizer_targets(
            seqs, shift_mode=sm, fork_frac=args.fork_frac
        )
        fit_r1 = fit_rank_adapter_kl(
            student,
            adapters,
            seqs,
            targets_r1,
            shared_vocab=stu_vocab,
            pad_token_id=tok_stu.pad_token_id,
            epochs=args.epochs,
            micro_batch_size=eff_micro_bs,
            lr=args.lr,
            eta_min=1e-5,
            grad_checkpointing=eff_grad_ckpt,
            seed=args.seed,
            save_path=ad_path if not run_r2 else None,
            tracker=v_tracker,
            warm_start=False,
            auto_lr=True,
            ref_key="lp_m2",
            warmup_frac=0.10,
            restore_best_epoch=True,
        )

        variant_entry: dict = {
            "shift_mode": sm,
            "rounds_executed": 1,
            "auto_triggered_round2": auto_r2,
            "ct_stats": ct_stats_r1,
            "compile": fit_r1,
            "adapter_path": str(ad_path),
        }

        if run_r2:
            r1_tmp_dir = Path(tempfile.mkdtemp(prefix="ct_r1_"))
            r1_tmp_pt = r1_tmp_dir / "r1_adapter.pt"
            save_rank_adapters(adapters, r1_tmp_pt)

            # Free student completely before vLLM + 14B teacher loading (saves ~18 GB CPU/GPU RAM)
            del student, adapters
            gc.collect()
            torch.cuda.empty_cache()

            try:
                r2_cache_file = adapter_dir / f"ct_r2_{args.scale}_{vname}_s{args.seed}.pt"
                if r2_cache_file.exists():
                    print(f"[Gate B R2] Loading cached Round-2 buffer from {r2_cache_file}", flush=True)
                    seqs_r2 = torch.load(r2_cache_file, map_location="cpu", weights_only=False)["seqs"]
                else:
                    with v_tracker.stage("prefix_gen"):
                        prompts_r2 = _get_prompt_pool()[args.n_calib : args.n_calib + args.n_calib_r2]
                        seqs_r2 = _generate_r2_prefixes(
                            args.m2_base,
                            r1_tmp_pt,
                            prompts_r2,
                            seed=args.seed + 1000,
                            rank=args.rank,
                            gpu_mem_util=args.gpu_mem_util,
                        )
                    torch.save({"seqs": seqs_r2}, r2_cache_file)

                # Cache frozen M2_base (scale=0) on P_2 and Round-1 policy pi_1 (scale=1) on B_2 = B_1 U P_2
                student = load_text_causal_lm(args.m2_base, device="cuda")
                for p in student.parameters():
                    p.requires_grad = False
                adapters = attach_rank_adapters(student, rank=args.rank)
                load_rank_adapters(adapters, r1_tmp_pt)

                b2 = list(seqs) + list(seqs_r2)
                with v_tracker.stage("logit_cache"):
                    if not all("lp_m2" in s and "top_idx" in s for s in seqs_r2):
                        for ad in adapters.values():
                            ad.scale = 0.0
                        cache_m2_topk_batched(
                            student,
                            seqs_r2,
                            shared_vocab=stu_vocab,
                            top_k=args.top_k,
                            pad_token_id=tok_stu.pad_token_id,
                            batch_size=args.cache_batch_size,
                        )
                    for ad in adapters.values():
                        ad.scale = 1.0
                    cache_student_at_topidx_batched(
                        student,
                        b2,
                        lp_key="lp_pi1",
                        ent_key="ent_pi1",
                        shared_vocab=stu_vocab,
                        pad_token_id=tok_stu.pad_token_id,
                        batch_size=args.cache_batch_size,
                    )

                del student, adapters
                gc.collect()
                torch.cuda.empty_cache()

                # Incremental teacher scoring on B_2: scores P_2 + only newly-flipped H(pi_1) forks in B_1
                with v_tracker.stage("logit_cache"):
                    cache_cross_tokenizer_teacher_on_forks(
                        args.m1_base,
                        b2,
                        tok_stu,
                        tok_tea,
                        key="lp_m1_base",
                        revision=args.m1_revision,
                        fork_frac=args.fork_frac,
                        fork_ent_key="ent_pi1",
                        only_missing=True,
                        use_bpm=args.use_bpm,
                        batch_size=eff_cache_bs_m1,
                    )
                    cache_cross_tokenizer_teacher_on_forks(
                        args.m1_rl,
                        b2,
                        tok_stu,
                        tok_tea,
                        key="lp_m1_rl",
                        fork_frac=args.fork_frac,
                        fork_ent_key="ent_pi1",
                        only_missing=True,
                        use_bpm=args.use_bpm,
                        batch_size=eff_cache_bs_m1,
                    )
                torch.save({"seqs": seqs_r2}, r2_cache_file)

                # Reload student with Round-1 Rank-1 weights and warm-start Round 2 (exact fixed-point Moving Anchor)
                student = load_text_causal_lm(args.m2_base, device="cuda")
                for p in student.parameters():
                    p.requires_grad = False
                adapters = attach_rank_adapters(student, rank=args.rank)
                load_rank_adapters(adapters, r1_tmp_pt)
                for ad in adapters.values():
                    ad.scale = 1.0

                targets_r2, ct_stats_r2 = build_cross_tokenizer_round2_proximal_targets(
                    b2, shift_mode=sm, fork_frac=args.fork_frac
                )
                fit_r2 = fit_rank_adapter_kl(
                    student,
                    adapters,
                    b2,
                    targets_r2,
                    shared_vocab=stu_vocab,
                    pad_token_id=tok_stu.pad_token_id,
                    epochs=args.epochs_r2,
                    micro_batch_size=args.micro_batch_size,
                    lr=args.lr,
                    eta_min=1e-5,
                    grad_checkpointing=args.grad_checkpointing,
                    seed=args.seed + 1000,
                    save_path=ad_path,
                    tracker=v_tracker,
                    warm_start=True,
                    auto_lr=True,
                    ref_key="lp_pi1",
                    warmup_frac=0.10,
                    restore_best_epoch=True,
                )
                variant_entry["rounds_executed"] = 2
                variant_entry["round1"] = {"ct_stats": ct_stats_r1, "compile": fit_r1}
                variant_entry["round2"] = {"ct_stats": ct_stats_r2, "compile": fit_r2}
                variant_entry["ct_stats"] = ct_stats_r2
                variant_entry["compile"] = fit_r2
            finally:
                shutil.rmtree(r1_tmp_dir, ignore_errors=True)

        del student, adapters
        gc.collect()
        torch.cuda.empty_cache()

        v_tracker.append_ledger()
        variant_entry["compute"] = v_tracker.summary()
        report["variants"][vname] = variant_entry
        atomic_write_json(out_file, report)

    if args.skip_eval:
        return

    pending_variants: list[tuple[str, list[AdapterSpec]]] = []
    if "base_eval" not in report:
        pending_variants.append(("__base__", []))
    for vname, entry in report["variants"].items():
        if "eval" not in entry and "adapter_path" in entry:
            pending_variants.append((vname, [AdapterSpec(path=entry["adapter_path"], scale=1.0)]))

    if pending_variants:
        def _save_ct(vname: str, v_bench: dict) -> None:
            if vname == "__base__":
                report["base_eval"] = v_bench
            else:
                report["variants"][vname]["eval"] = v_bench
            atomic_write_json(out_file, report)

        eval_max_len = (
            max(3072, recommend_max_model_len(args.suites))
            if args.prompt_mode == "math_4shot"
            else recommend_max_model_len(args.suites)
        )
        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            variants=pending_variants,
            suites=args.suites,
            prompt_mode=args.prompt_mode,
            seed=args.seed,
            max_model_len=eval_max_len,
            max_lora_rank=max(32, args.rank),
            gpu_memory_utilization=args.gpu_mem_util,
            on_variant_done=_save_ct,
        )


if __name__ == "__main__":
    main()
