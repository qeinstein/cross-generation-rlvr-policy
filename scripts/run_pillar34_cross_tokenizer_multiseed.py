#!/usr/bin/env python3
"""Multi-Seed Batched Cross-Tokenizer Offline Fork Compiler for Pillars 3 & 4 (Steps 18-19).

2.5-3x faster than running 3 separate single-seed scripts with 100% bit-for-bit identical per-seed math:
  - 1 vLLM boot for all 3 seeds' Round-1 unlabeled prefix generation (strictly independent per-seed prompts/seeds).
  - 1 M2_base load + 1 M1_base load + 1 M1_rl load across ALL 3 seeds (67% fewer 14B/7B disk loads!).
  - 1 M2_base Round-1 fit loop across all 3 seeds (resets Rank-1 adapter between seeds).
  - 1 batched Round-2 prefix gen + 1 M2_base + 1 M1_base + 1 M1_rl load across all Round-2 seeds.
  - 1 single-session vLLM evaluation evaluating Base ONCE + all 3 seeds (saves 2 redundant full Base evals!).

Usage:
  python3 scripts/run_pillar34_cross_tokenizer_multiseed.py \
      --m1-base Qwen/Qwen2.5-14B \
      --m1-rl hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo \
      --m2-base NousResearch/Meta-Llama-3.1-8B \
      --scale 8B_llama31 --prompt-mode math_4shot \
      --seeds 42 123 456 \
      --suites math500 amc23 aime_24_26 \
      --out-prefix step18_llama31_8b
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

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
    generate_unlabeled_prefixes_vllm_grouped,
    load_text_causal_lm,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters, save_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.gpu_profile import can_keep_student_on_gpu_during_teacher, recommend_compile_limits
from src.eval_harness.model_loader import (
    AdapterSpec,
    MergedModelContext,
    export_adapters_as_peft_dir,
    should_prefer_merged_vllm,
)
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session, recommend_max_model_len


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed batched Cross-Tokenizer Compiler (Pillars 3 & 4).")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m1-revision", default=None)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--prompt-mode", default="base", choices=["base", "math_4shot"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23", "aime_24_26"])
    parser.add_argument("--n-calib", type=int, default=256)
    parser.add_argument("--n-calib-r2", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--fork-frac", type=float, default=DEFAULT_CONFIG.fork_frac)
    parser.add_argument("--rank", type=int, default=DEFAULT_CONFIG.rank)
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.epochs_r1)
    parser.add_argument("--epochs-r2", type=int, default=DEFAULT_CONFIG.epochs_r2)
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG.base_lr)
    parser.add_argument("--tau-delta", type=float, default=DEFAULT_CONFIG.tau_delta)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--use-bpm", action="store_true")
    parser.add_argument(
        "--no-round2",
        action="store_true",
        help="Disable automatic Round-2 moving anchor (used by the 1R AllTok cross-tokenizer ablation)",
    )
    parser.add_argument(
        "--reuse-r1-cache",
        default=None,
        help="Optional existing R1 cache .pt (e.g. from shared_support s42) to reuse prefixes, lp_m2, and already-scored forks",
    )
    parser.add_argument(
        "--reuse-base-eval-json",
        default=None,
        help="Optional existing result JSON whose base_eval is reused instead of re-evaluating Base",
    )
    parser.add_argument("--adapter-dir", default="results/adapters/pillar34")
    parser.add_argument("--out-dir", default="results/evals")
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    args = parser.parse_args()

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_tag = "bpm" if args.use_bpm else "shared_support"
    if args.fork_frac >= 0.999:
        variant_tag = f"{variant_tag}_alltok"

    tok_stu = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    raw_stu_eos = tok_stu.eos_token_id
    stu_eos_scalar = int(raw_stu_eos[0]) if isinstance(raw_stu_eos, (list, tuple)) else (int(raw_stu_eos) if raw_stu_eos is not None else 0)
    if tok_stu.pad_token_id is None:
        tok_stu.pad_token_id = stu_eos_scalar
    stu_vocab = len(tok_stu)

    def _atomic_torch_save(obj: Any, dst: Path) -> None:
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            torch.save(obj, tmp)
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    tok_tea_kw: dict[str, Any] = {"trust_remote_code": True}
    if args.m1_revision is not None:
        tok_tea_kw["revision"] = args.m1_revision
    tok_tea = AutoTokenizer.from_pretrained(args.m1_base, **tok_tea_kw)

    lim = recommend_compile_limits(
        args.m1_base,
        args.m2_base,
        requested_micro_bs=args.micro_batch_size,
        requested_cache_bs=args.cache_batch_size,
        requested_grad_ckpt=args.grad_checkpointing,
    )
    vllm_max_seqs = int(lim["vllm_max_num_seqs"])
    eff_cache_m2 = int(lim["cache_bs_m2"])
    eff_cache_m1 = int(lim["cache_bs_m1"])
    eff_softmax_chunk = int(lim["softmax_chunk"])
    eff_micro_bs = int(lim["micro_bs"])
    eff_grad_ckpt = bool(lim["grad_ckpt"])

    reports: dict[int, dict[str, Any]] = {}
    adapter_paths: dict[int, Path] = {}
    pending_compile_seeds: list[int] = []

    for s in args.seeds:
        fp = out_dir / f"{args.out_prefix}_s{s}.json"
        if fp.exists():
            rep = json.loads(fp.read_text(encoding="utf-8"))
        else:
            rep = {
                "meta": {
                    "experiment": "pillar34_cross_tokenizer",
                    "m1_base": args.m1_base,
                    "m1_rl": args.m1_rl,
                    "m1_revision": args.m1_revision,
                    "m2_base": args.m2_base,
                    "scale": args.scale,
                    "prompt_mode": args.prompt_mode,
                    "variant": variant_tag,
                    "seed": s,
                    "rank": args.rank,
                    "top_k": args.top_k,
                },
            }
        reports[s] = rep
        ad_p = adapter_dir / f"{args.scale}_{variant_tag}_r{args.rank}_s{s}.pt"
        adapter_paths[s] = ad_p
        if "compile" not in rep or not ad_p.exists():
            pending_compile_seeds.append(s)

    if pending_compile_seeds:
        trackers = {
            s: ComputeTracker(
                run_id=f"ct_{args.scale.lower()}_{variant_tag}_s{s}",
                scale=args.scale,
                method=f"ct_{variant_tag}",
                n_gpus=1,
            )
            for s in pending_compile_seeds
        }
        prompts_r1: dict[int, list[str]] = {}
        prompts_r2: dict[int, list[str]] = {}
        for s in pending_compile_seeds:
            pool = load_unlabeled_math_calibration_prompts(
                args.n_calib + args.n_calib_r2, seed=s, prompt_mode=args.prompt_mode, tokenizer=tok_stu
            )
            prompts_r1[s] = pool[: args.n_calib]
            prompts_r2[s] = pool[args.n_calib : args.n_calib + args.n_calib_r2]

        # 1. Batched Round-1 prefix gen & teacher caching (1 vLLM boot, 1 M2, 1 M1_base, 1 M1_rl!)
        seqs_r1: dict[int, list[dict[str, Any]]] = {}
        uncached_r1: list[int] = []
        partial_r1_seeds: list[int] = []
        for s in pending_compile_seeds:
            cf = adapter_dir / f"ct_r1_{args.scale}_{variant_tag}_s{s}.pt"
            if cf.exists():
                obj = torch.load(cf, map_location="cpu", weights_only=False)
                seqs_r1[s] = obj["seqs"]
                pt = obj.get("timing", {})
                if pt.get("prefix_gen_sec", 0.0) > 0:
                    trackers[s].record_stage("prefix_gen", float(pt["prefix_gen_sec"]))
                if pt.get("logit_cache_sec", 0.0) > 0:
                    trackers[s].record_stage("logit_cache", float(pt["logit_cache_sec"]))
            elif args.reuse_r1_cache and len(pending_compile_seeds) == 1 and Path(args.reuse_r1_cache).exists():
                obj = torch.load(args.reuse_r1_cache, map_location="cpu", weights_only=False)
                prov = obj.get("provenance")
                if prov is not None:
                    expected_prov = {
                        "m1_base": args.m1_base,
                        "m1_rl": args.m1_rl,
                        "m2_base": args.m2_base,
                        "seed": s,
                        "top_k": args.top_k,
                        "use_bpm": bool(args.use_bpm),
                    }
                    mismatches = {k: (prov.get(k), v) for k, v in expected_prov.items() if prov.get(k) != v}
                    if mismatches:
                        raise ValueError(f"--reuse-r1-cache provenance mismatch for {args.reuse_r1_cache}: {mismatches}")
                seqs_r1[s] = obj["seqs"]
                pt = obj.get("timing", {})
                if pt.get("prefix_gen_sec", 0.0) > 0:
                    trackers[s].record_stage("prefix_gen", float(pt["prefix_gen_sec"]))
                if pt.get("logit_cache_sec", 0.0) > 0:
                    trackers[s].record_stage("logit_cache", float(pt["logit_cache_sec"]))
                partial_r1_seeds.append(s)
                print(f"[Pillar34 {args.scale} s{s}] Reusing R1 prefixes & lp_m2 from {args.reuse_r1_cache}", flush=True)
            else:
                uncached_r1.append(s)

        m2_held = None
        if partial_r1_seeds:
            t1_p = time.perf_counter()
            p_lens = [len(seqs_r1[s]) for s in partial_r1_seeds]
            flat_p = [seq for s in partial_r1_seeds for seq in seqs_r1[s]]
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_base, flat_p, tok_stu, tok_tea, key="lp_m1_base",
                revision=args.m1_revision, fork_frac=args.fork_frac, group_lengths=p_lens,
                only_missing=True, use_bpm=args.use_bpm, batch_size=eff_cache_m1, softmax_chunk=eff_softmax_chunk,
            )
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_rl, flat_p, tok_stu, tok_tea, key="lp_m1_rl",
                fork_frac=args.fork_frac, group_lengths=p_lens,
                only_missing=True, use_bpm=args.use_bpm, batch_size=eff_cache_m1, softmax_chunk=eff_softmax_chunk,
            )
            c1_p = (time.perf_counter() - t1_p) / len(partial_r1_seeds)
            for s in partial_r1_seeds:
                trackers[s].record_stage("logit_cache", c1_p)
                cf = adapter_dir / f"ct_r1_{args.scale}_{variant_tag}_s{s}.pt"
                _atomic_torch_save(
                    {
                        "seqs": seqs_r1[s],
                        "provenance": {
                            "m1_base": args.m1_base, "m1_rl": args.m1_rl, "m2_base": args.m2_base,
                            "seed": s, "top_k": args.top_k, "use_bpm": bool(args.use_bpm),
                        },
                        "timing": {
                            "prefix_gen_sec": float(trackers[s].stage_seconds.get("prefix_gen", 0.0)),
                            "logit_cache_sec": float(trackers[s].stage_seconds.get("logit_cache", 0.0)),
                        },
                    },
                    cf,
                )
        if uncached_r1:
            t0 = time.perf_counter()
            grouped_r1 = generate_unlabeled_prefixes_vllm_grouped(
                args.m2_base,
                [{"prompts": prompts_r1[s], "seed": s} for s in uncached_r1],
                gpu_memory_utilization=args.gpu_mem_util,
                max_num_seqs=vllm_max_seqs,
            )
            g1_sec = (time.perf_counter() - t0) / len(uncached_r1)
            for s, sq in zip(uncached_r1, grouped_r1):
                seqs_r1[s] = sq
                trackers[s].record_stage("prefix_gen", g1_sec)

            t1 = time.perf_counter()
            r1_group_lengths = [len(seqs_r1[s]) for s in uncached_r1]
            flat_r1 = [seq for s in uncached_r1 for seq in seqs_r1[s]]
            m2_mdl = load_text_causal_lm(args.m2_base, device="cuda", dtype=torch.bfloat16, attn_implementation="auto")
            cache_m2_topk_batched(
                m2_mdl,
                flat_r1,
                shared_vocab=stu_vocab,
                top_k=args.top_k,
                pad_token_id=tok_stu.pad_token_id,
                batch_size=eff_cache_m2,
                softmax_chunk=eff_softmax_chunk,
            )
            if can_keep_student_on_gpu_during_teacher(args.m1_base, args.m2_base):
                m2_held = m2_mdl
            else:
                del m2_mdl
                _cleanup_gpu()

            cache_cross_tokenizer_teacher_on_forks(
                args.m1_base,
                flat_r1,
                tok_stu,
                tok_tea,
                key="lp_m1_base",
                revision=args.m1_revision,
                fork_frac=args.fork_frac,
                group_lengths=r1_group_lengths,
                use_bpm=args.use_bpm,
                batch_size=eff_cache_m1,
                softmax_chunk=eff_softmax_chunk,
            )
            cache_cross_tokenizer_teacher_on_forks(
                args.m1_rl,
                flat_r1,
                tok_stu,
                tok_tea,
                key="lp_m1_rl",
                fork_frac=args.fork_frac,
                group_lengths=r1_group_lengths,
                use_bpm=args.use_bpm,
                batch_size=eff_cache_m1,
                softmax_chunk=eff_softmax_chunk,
            )
            c1_sec = (time.perf_counter() - t1) / len(uncached_r1)
            for s in uncached_r1:
                trackers[s].record_stage("logit_cache", c1_sec)
                cf = adapter_dir / f"ct_r1_{args.scale}_{variant_tag}_s{s}.pt"
                _atomic_torch_save(
                    {
                        "seqs": seqs_r1[s],
                        "provenance": {
                            "m1_base": args.m1_base, "m1_rl": args.m1_rl, "m2_base": args.m2_base,
                            "seed": s, "top_k": args.top_k, "use_bpm": bool(args.use_bpm),
                        },
                        "timing": {"prefix_gen_sec": g1_sec, "logit_cache_sec": c1_sec},
                    },
                    cf,
                )

        # 2. Load M2_base ONCE and fit Round 1 across all pending seeds
        student = m2_held if m2_held is not None else load_text_causal_lm(
            args.m2_base, device="cuda", dtype=torch.bfloat16, attn_implementation="auto"
        )
        m2_held = None
        for p in student.parameters():
            p.requires_grad = False
        adapters = attach_rank_adapters(student, rank=args.rank)

        r2_seeds: list[int] = []
        r1_tmp_root = Path(tempfile.mkdtemp(prefix="ct_ms_r1_"))
        r1_pt_by_seed: dict[int, Path] = {}
        r1_peft_by_seed: dict[int, str] = {}

        try:
            for s in pending_compile_seeds:
                diag = compute_cross_tokenizer_shift_diagnostics(seqs_r1[s], fork_frac=args.fork_frac)
                run_r2 = (not args.no_round2) and should_run_round2(diag, tau_delta=args.tau_delta)
                targets_r1, stats_r1 = build_cross_tokenizer_targets(
                    seqs_r1[s], shift_mode="raw_rl", fork_frac=args.fork_frac
                )
                fit_r1 = fit_rank_adapter_kl(
                    student,
                    adapters,
                    seqs_r1[s],
                    targets_r1,
                    shared_vocab=stu_vocab,
                    pad_token_id=tok_stu.pad_token_id,
                    epochs=args.epochs,
                    micro_batch_size=eff_micro_bs,
                    lr=args.lr,
                    eta_min=1e-5,
                    grad_checkpointing=eff_grad_ckpt,
                    seed=s,
                    save_path=adapter_paths[s] if not run_r2 else None,
                    tracker=trackers[s],
                    warm_start=False,
                    auto_lr=True,
                    ref_key="lp_m2",
                    warmup_frac=0.10,
                    restore_best_epoch=True,
                )
                audit_frac = args.fork_frac if args.fork_frac < 0.99 else DEFAULT_CONFIG.fork_frac
                reports[s]["tokenizer_invariance_audit"] = audit_tokenizer_invariance(
                    seqs_r1[s], tok_stu, tok_tea, fork_frac=audit_frac, use_cached_alignment=True
                )
                reports[s]["compile"] = {
                    "shift_diagnostics": diag,
                    "auto_triggered_round2": run_r2,
                    "rounds_executed": 1,
                    "round1": {"ct_stats": stats_r1, "fit": fit_r1},
                }
                if run_r2:
                    r2_seeds.append(s)
                    pt_s = r1_tmp_root / f"r1_s{s}.pt"
                    save_rank_adapters(adapters, pt_s)
                    r1_pt_by_seed[s] = pt_s
                    if not should_prefer_merged_vllm(args.m2_base):
                        peft_s, _ = export_adapters_as_peft_dir(
                            [AdapterSpec(path=str(pt_s), scale=1.0)],
                            r1_tmp_root / f"peft_s{s}",
                        )
                        r1_peft_by_seed[s] = peft_s

            # 3. Batched Round 2 across all Round-2 seeds (1 vLLM boot, 1 M1_base, 1 M1_rl!)
            if r2_seeds:
                del student, adapters
                _cleanup_gpu()

                seqs_r2: dict[int, list[dict[str, Any]]] = {}
                uncached_r2: list[int] = []
                for s in r2_seeds:
                    cf2 = adapter_dir / f"ct_r2_{args.scale}_{variant_tag}_s{s}.pt"
                    if cf2.exists():
                        obj2 = torch.load(cf2, map_location="cpu", weights_only=False)
                        seqs_r2[s] = obj2["seqs"]
                        pt2 = obj2.get("timing", {})
                        if pt2.get("prefix_gen_sec", 0.0) > 0:
                            trackers[s].record_stage("prefix_gen", float(pt2["prefix_gen_sec"]))
                        if pt2.get("logit_cache_sec", 0.0) > 0:
                            trackers[s].record_stage("logit_cache", float(pt2["logit_cache_sec"]))
                    else:
                        uncached_r2.append(s)

                if uncached_r2:
                    t_g2 = time.perf_counter()
                    if should_prefer_merged_vllm(args.m2_base):
                        for s in uncached_r2:
                            with MergedModelContext(
                                args.m2_base, [AdapterSpec(path=str(r1_pt_by_seed[s]), scale=1.0)]
                            ) as merged_dir:
                                seqs_r2[s] = generate_unlabeled_prefixes_vllm(
                                    merged_dir,
                                    prompts_r2[s],
                                    seed=s + 1000,
                                    gpu_memory_utilization=args.gpu_mem_util,
                                    max_num_seqs=vllm_max_seqs,
                                )
                    else:
                        try:
                            grouped_r2 = generate_unlabeled_prefixes_vllm_grouped(
                                args.m2_base,
                                [
                                    {"prompts": prompts_r2[s], "seed": s + 1000, "lora_path": r1_peft_by_seed[s]}
                                    for s in uncached_r2
                                ],
                                gpu_memory_utilization=args.gpu_mem_util,
                                max_lora_rank=max(8, args.rank),
                                max_num_seqs=vllm_max_seqs,
                            )
                            for s, sq in zip(uncached_r2, grouped_r2):
                                seqs_r2[s] = sq
                        except Exception:
                            for s in uncached_r2:
                                with MergedModelContext(
                                    args.m2_base, [AdapterSpec(path=str(r1_pt_by_seed[s]), scale=1.0)]
                                ) as merged_dir:
                                    seqs_r2[s] = generate_unlabeled_prefixes_vllm(
                                        merged_dir,
                                        prompts_r2[s],
                                        seed=s + 1000,
                                        gpu_memory_utilization=args.gpu_mem_util,
                                        max_num_seqs=vllm_max_seqs,
                                    )
                    g2_sec = (time.perf_counter() - t_g2) / len(uncached_r2)
                    for s in uncached_r2:
                        trackers[s].record_stage("prefix_gen", g2_sec)

                t_c2 = time.perf_counter()
                student = load_text_causal_lm(args.m2_base, device="cuda", dtype=torch.bfloat16, attn_implementation="auto")
                for p in student.parameters():
                    p.requires_grad = False
                adapters = attach_rank_adapters(student, rank=args.rank)

                flat_r2 = [seq for s in r2_seeds for seq in seqs_r2[s] if "lp_m2" not in seq or "top_idx" not in seq]
                if flat_r2:
                    for ad in adapters.values():
                        ad.scale = 0.0
                    cache_m2_topk_batched(
                        student,
                        flat_r2,
                        shared_vocab=stu_vocab,
                        top_k=args.top_k,
                        pad_token_id=tok_stu.pad_token_id,
                        batch_size=eff_cache_m2,
                        softmax_chunk=eff_softmax_chunk,
                    )

                all_b2_flat: list[dict[str, Any]] = []
                b2_group_lengths: list[int] = []
                for s in r2_seeds:
                    load_rank_adapters(adapters, r1_pt_by_seed[s])
                    for ad in adapters.values():
                        ad.scale = 1.0
                    b2_s = list(seqs_r1[s]) + list(seqs_r2[s])
                    cache_student_at_topidx_batched(
                        student,
                        b2_s,
                        lp_key="lp_pi1",
                        ent_key="ent_pi1",
                        shared_vocab=stu_vocab,
                        pad_token_id=tok_stu.pad_token_id,
                        batch_size=eff_cache_m2,
                        softmax_chunk=eff_softmax_chunk,
                    )
                    all_b2_flat.extend(b2_s)
                    b2_group_lengths.append(len(b2_s))

                keep_vram = can_keep_student_on_gpu_during_teacher(args.m1_base, args.m2_base)
                if not keep_vram:
                    del student, adapters
                    _cleanup_gpu()

                cache_cross_tokenizer_teacher_on_forks(
                    args.m1_base,
                    all_b2_flat,
                    tok_stu,
                    tok_tea,
                    key="lp_m1_base",
                    revision=args.m1_revision,
                    fork_frac=args.fork_frac,
                    fork_ent_key="ent_pi1",
                    group_lengths=b2_group_lengths,
                    only_missing=True,
                    use_bpm=args.use_bpm,
                    batch_size=eff_cache_m1,
                    softmax_chunk=eff_softmax_chunk,
                )
                cache_cross_tokenizer_teacher_on_forks(
                    args.m1_rl,
                    all_b2_flat,
                    tok_stu,
                    tok_tea,
                    key="lp_m1_rl",
                    fork_frac=args.fork_frac,
                    fork_ent_key="ent_pi1",
                    group_lengths=b2_group_lengths,
                    only_missing=True,
                    use_bpm=args.use_bpm,
                    batch_size=eff_cache_m1,
                    softmax_chunk=eff_softmax_chunk,
                )
                c2_sec = (time.perf_counter() - t_c2) / len(r2_seeds)
                for s in r2_seeds:
                    trackers[s].record_stage("logit_cache", c2_sec)
                    _atomic_torch_save(
                        {
                            "seqs": seqs_r2[s],
                            "timing": {
                                "prefix_gen_sec": float(trackers[s].stage_seconds.get("prefix_gen", 0.0)),
                                "logit_cache_sec": c2_sec,
                            },
                        },
                        adapter_dir / f"ct_r2_{args.scale}_{variant_tag}_s{s}.pt",
                    )

                if not keep_vram:
                    student = load_text_causal_lm(
                        args.m2_base, device="cuda", dtype=torch.bfloat16, attn_implementation="auto"
                    )
                    for p in student.parameters():
                        p.requires_grad = False
                    adapters = attach_rank_adapters(student, rank=args.rank)

                for s in r2_seeds:
                    load_rank_adapters(adapters, r1_pt_by_seed[s])
                    for ad in adapters.values():
                        ad.scale = 1.0
                    b2_s = list(seqs_r1[s]) + list(seqs_r2[s])
                    targets_r2, stats_r2 = build_cross_tokenizer_round2_proximal_targets(
                        b2_s, shift_mode="raw_rl", fork_frac=args.fork_frac
                    )
                    fit_r2 = fit_rank_adapter_kl(
                        student,
                        adapters,
                        b2_s,
                        targets_r2,
                        shared_vocab=stu_vocab,
                        pad_token_id=tok_stu.pad_token_id,
                        epochs=args.epochs_r2,
                        micro_batch_size=eff_micro_bs,
                        lr=args.lr,
                        eta_min=1e-5,
                        grad_checkpointing=eff_grad_ckpt,
                        seed=s + 1000,
                        save_path=adapter_paths[s],
                        tracker=trackers[s],
                        warm_start=True,
                        auto_lr=True,
                        ref_key="lp_pi1",
                        warmup_frac=0.10,
                        restore_best_epoch=True,
                    )
                    reports[s]["compile"]["rounds_executed"] = 2
                    reports[s]["compile"]["round2"] = {"ct_stats": stats_r2, "fit": fit_r2}

            for s in pending_compile_seeds:
                e2e_s = (
                    float(trackers[s].stage_seconds.get("prefix_gen", 0.0))
                    + float(trackers[s].stage_seconds.get("logit_cache", 0.0))
                    + float(trackers[s].stage_seconds.get("adapter_fit", 0.0))
                )
                trackers[s]._prior_wall_sec = 0.0
                trackers[s]._started_at = time.perf_counter() - e2e_s
                reports[s]["compile"]["compute"] = trackers[s].summary()
                trackers[s].append_ledger(args.ledger)
                atomic_write_json(out_dir / f"{args.out_prefix}_s{s}.json", reports[s])
                print(
                    f"[Pillar34 {args.scale} s{s}] rounds={reports[s]['compile']['rounds_executed']} | "
                    f"e2e={reports[s]['compile']['compute']['offline_e2e_sec']:.1f}s",
                    flush=True,
                )
        finally:
            shutil.rmtree(r1_tmp_root, ignore_errors=True)
            try:
                del student, adapters
            except UnboundLocalError:
                pass
            _cleanup_gpu()

    # 4. Single-session vLLM evaluation: Base ONCE + all missing seeds!
    pending_variants: list[tuple[str, list[AdapterSpec], int]] = []
    any_base = next(
        (
            reports[s]["base_eval"]
            for s in args.seeds
            if "base_eval" in reports[s] and all(b in reports[s]["base_eval"] for b in args.suites)
        ),
        None,
    )
    if any_base is None and args.reuse_base_eval_json and Path(args.reuse_base_eval_json).exists():
        ref_doc = json.loads(Path(args.reuse_base_eval_json).read_text(encoding="utf-8"))
        ref_meta = ref_doc.get("meta", {})
        if ref_meta.get("m2_base") == args.m2_base and ref_meta.get("prompt_mode") == args.prompt_mode:
            cand_base = ref_doc.get("base_eval", {})
            if all(b in cand_base for b in args.suites):
                any_base = {b: cand_base[b] for b in args.suites}
                print(f"[Pillar34 {args.scale}] Reusing base_eval from {args.reuse_base_eval_json}", flush=True)
        else:
            print(
                f"[Pillar34 {args.scale}] Ignoring --reuse-base-eval-json {args.reuse_base_eval_json} "
                f"(meta mismatch: {ref_meta.get('m2_base')}/{ref_meta.get('prompt_mode')})",
                flush=True,
            )
    if any_base is None:
        pending_variants.append(("__base__", [], args.seeds[0]))
    else:
        for s in args.seeds:
            reports[s]["base_eval"] = any_base
            atomic_write_json(out_dir / f"{args.out_prefix}_s{s}.json", reports[s])

    seed_by_vname: dict[str, int] = {}
    for s in args.seeds:
        if "eval" not in reports[s] or any(b not in reports[s]["eval"] for b in args.suites):
            vname = f"s{s}_{variant_tag}"
            seed_by_vname[vname] = s
            pending_variants.append((vname, [AdapterSpec(path=str(adapter_paths[s]), scale=1.0)], s))

    if not pending_variants:
        print(f"[Pillar34 {args.scale}] All evaluations already complete!", flush=True)
        return

    missing_suites = [
        b
        for b in args.suites
        if any(b not in reports[s].get("base_eval", {}) for s in args.seeds)
        or any(b not in reports[s].get("eval", {}) for s in args.seeds)
    ]

    def _on_done(vname: str, v_bench: dict) -> None:
        if vname == "__base__":
            for s in args.seeds:
                dst = reports[s].setdefault("base_eval", {})
                for b, bval in v_bench.items():
                    dst.setdefault(b, bval)
                atomic_write_json(out_dir / f"{args.out_prefix}_s{s}.json", reports[s])
        else:
            s = seed_by_vname[vname]
            dst = reports[s].setdefault("eval", {})
            for b, bval in v_bench.items():
                dst.setdefault(b, bval)
            atomic_write_json(out_dir / f"{args.out_prefix}_s{s}.json", reports[s])

    eval_max_len = (
        max(3072, recommend_max_model_len(missing_suites, model_id=args.m2_base))
        if args.prompt_mode == "math_4shot"
        else recommend_max_model_len(missing_suites, model_id=args.m2_base)
    )
    evaluate_variants_single_vllm_session(
        base_model=args.m2_base,
        variants=pending_variants,
        suites=missing_suites,
        prompt_mode=args.prompt_mode,
        seed=args.seeds[0],
        max_model_len=eval_max_len,
        max_lora_rank=max(8, args.rank),
        max_loras=max(1, min(8, len(seed_by_vname))),
        gpu_memory_utilization=args.gpu_mem_util,
        on_variant_done=_on_done,
        release_gpu_when_generated=True,
    )


if __name__ == "__main__":
    main()
