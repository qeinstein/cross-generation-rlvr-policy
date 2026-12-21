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
    generate_unlabeled_prefixes_vllm_grouped,
    load_text_causal_lm,
    load_unlabeled_code_calibration_prompts,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import attach_rank_adapters
from src.eval_harness.accounting import ComputeTracker
from src.eval_harness.gpu_profile import get_gpu_profile, is_14b_plus_model, is_mid_7b_9b_model
from src.eval_harness.model_loader import AdapterSpec, MergedModelContext
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session, recommend_max_model_len


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _is_large_model(model_id: str) -> bool:
    return is_14b_plus_model(model_id)


def _is_mid_or_large_model(model_id: str) -> bool:
    return is_14b_plus_model(model_id) or is_mid_7b_9b_model(model_id)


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
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional multi-seed fused mode (e.g. --seeds 42 123 456); requires --out-prefix instead of --output",
    )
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
    parser.add_argument("--output", default=None)
    parser.add_argument("--out-prefix", default=None, help="Output prefix for --seeds mode: <out-prefix>_s{seed}.json")
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds] if args.seeds else [int(args.seed)]
    if args.seeds and not args.out_prefix:
        raise ValueError("--out-prefix is required when --seeds is specified")
    if not args.seeds and not args.output:
        raise ValueError("--output is required in single-seed mode")

    def _out_path_for(s: int) -> Path:
        return Path(f"{args.out_prefix}_s{s}.json") if args.out_prefix else Path(args.output)

    import hashlib
    import json
    import time as _time

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Skip seeds already complete on disk
    pending_seeds: list[int] = []
    for s in seeds:
        op = _out_path_for(s)
        if op.exists():
            try:
                if "variants" in json.loads(op.read_text(encoding="utf-8")):
                    continue
            except Exception:
                pass
        pending_seeds.append(s)
    if not pending_seeds:
        print(f"[Step 15 offline {args.scale}] All seeds already complete!", flush=True)
        return

    tok_m2_kw: dict[str, Any] = {"trust_remote_code": True}
    if args.m2_revision is not None:
        tok_m2_kw["revision"] = args.m2_revision
    tok_m2 = AutoTokenizer.from_pretrained(args.m2_base, **tok_m2_kw)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = tok_m2.eos_token_id[0] if isinstance(tok_m2.eos_token_id, (list, tuple)) else tok_m2.eos_token_id
    pad_id = int(tok_m2.pad_token_id)

    loader_fn = (
        load_unlabeled_code_calibration_prompts
        if args.domain == "code"
        else load_unlabeled_math_calibration_prompts
    )
    gen_stop = prefix_stop_strings(args.domain, args.prompt_mode)  # no ``` stop for chat-format code
    pm_suffix = f"_{args.prompt_mode}" if args.prompt_mode != "base" else ""
    cfg_sig = hashlib.sha256(
        f"{args.m1_rl}|{args.m1_rl_adapter}|{args.m2_base}|{args.m1_revision}|{args.m2_revision}|{args.n_prefixes}|{args.max_new_tokens}|{args.prompt_mode}".encode()
    ).hexdigest()[:8]

    def _atomic_torch_save(obj: Any, dst: Path) -> None:
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            torch.save(obj, tmp)
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    prompts_by_seed: dict[int, list[str]] = {}
    tags_by_seed: dict[int, str] = {}
    trackers_sft: dict[int, ComputeTracker] = {}
    trackers_dpo: dict[int, ComputeTracker] = {}
    for s in pending_seeds:
        prompts_by_seed[s] = loader_fn(
            n_prompts=args.n_prefixes, seed=s, prompt_mode=args.prompt_mode, tokenizer=tok_m2
        )
        tag = f"{args.scale.lower().replace('.', '')}_{args.domain}{pm_suffix}_s{s}"
        tags_by_seed[s] = tag
        trackers_sft[s] = ComputeTracker(run_id=f"rank1_offline_sft_{tag}", method="rank1_offline_sft", scale=args.scale, n_gpus=1)
        trackers_dpo[s] = ComputeTracker(run_id=f"rank1_offline_dpo_{tag}", method="rank1_offline_dpo", scale=args.scale, n_gpus=1)

    # 1. Generate (or load cached) chosen rollouts y_w ~ M1_RL across all uncached seeds in ONE vLLM boot
    chosen_by_seed: dict[int, list[dict[str, Any]]] = {}
    uncached_chosen: list[int] = []
    for s in pending_seeds:
        cf = cache_dir / f"chosen_m1rl_{tags_by_seed[s]}_{cfg_sig}.pt"
        if cf.exists():
            obj = torch.load(cf, map_location="cpu", weights_only=False)
            chosen_by_seed[s] = obj["seqs"] if isinstance(obj, dict) else obj
            gsec = float(obj.get("gen_sec", 0.0)) if isinstance(obj, dict) else 0.0
            if gsec > 0.0:
                trackers_sft[s].record_stage("prefix_gen", gsec)
                trackers_dpo[s].record_stage("prefix_gen", gsec)
        else:
            uncached_chosen.append(s)

    if uncached_chosen:
        t0 = _time.perf_counter()
        groups = [{"prompts": prompts_by_seed[s], "seed": s} for s in uncached_chosen]
        m1_max_seqs = 256 if (_is_large_model(args.m1_rl) and get_gpu_profile().is_80gb_class) else (64 if _is_large_model(args.m1_rl) else 512)
        if args.m1_rl_adapter is not None:
            with MergedModelContext(
                args.m1_rl, [AdapterSpec(path=str(args.m1_rl_adapter), scale=1.0)], revision=args.m1_revision
            ) as merged_m1:
                grouped_chosen = generate_unlabeled_prefixes_vllm_grouped(
                    merged_m1, groups, max_new_tokens=args.max_new_tokens, temperature=1.0, top_p=0.95,
                    stop=gen_stop, max_num_seqs=m1_max_seqs,
                )
        else:
            grouped_chosen = generate_unlabeled_prefixes_vllm_grouped(
                args.m1_rl, groups, revision=args.m1_revision, max_new_tokens=args.max_new_tokens,
                temperature=1.0, top_p=0.95, stop=gen_stop, max_num_seqs=m1_max_seqs,
            )
        gen_sec_each = (_time.perf_counter() - t0) / len(uncached_chosen)
        for s, seqs_s in zip(uncached_chosen, grouped_chosen):
            chosen_by_seed[s] = seqs_s
            trackers_sft[s].record_stage("prefix_gen", gen_sec_each)
            trackers_dpo[s].record_stage("prefix_gen", gen_sec_each)
            cf = cache_dir / f"chosen_m1rl_{tags_by_seed[s]}_{cfg_sig}.pt"
            _atomic_torch_save({"seqs": seqs_s, "gen_sec": gen_sec_each}, cf)
        _cleanup_gpu()

    # Retokenize chosen text with student tokenizer if vocabs differ, preserving EOS!
    tok_m1_kw: dict[str, Any] = {"trust_remote_code": True}
    if args.m1_revision is not None:
        tok_m1_kw["revision"] = args.m1_revision
    tok_m1 = AutoTokenizer.from_pretrained(args.m1_rl, **tok_m1_kw)
    if tok_m1.get_vocab() != tok_m2.get_vocab():
        m1_eos_raw = tok_m1.eos_token_id
        m1_eos_set = set(m1_eos_raw) if isinstance(m1_eos_raw, (list, tuple)) else ({int(m1_eos_raw)} if m1_eos_raw is not None else set())
        m2_eos_raw = tok_m2.eos_token_id
        m2_eos_id = int(m2_eos_raw[0]) if isinstance(m2_eos_raw, (list, tuple)) else (int(m2_eos_raw) if m2_eos_raw is not None else None)
        for s in pending_seeds:
            retok_chosen: list[dict[str, Any]] = []
            for idx_fallback, seq in enumerate(chosen_by_seed[s]):
                pidx = int(seq.get("prompt_idx", idx_fallback))
                prompt_str = prompts_by_seed[s][pidx]
                gen_ids = seq["ids"][int(seq["p_len"]) :].tolist()
                ended_with_eos = bool(gen_ids) and (int(gen_ids[-1]) in m1_eos_set)
                gen_text = tok_m1.decode(gen_ids, skip_special_tokens=True)
                # Chat templates in instruct mode already emit BOS; avoid double-BOS on cross-vocab retokenization
                p_ids = tok_m2.encode(prompt_str, add_special_tokens=(args.prompt_mode != "instruct"))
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
            chosen_by_seed[s] = retok_chosen

    # 2. Generate (or load cached) rejected rollouts y_l ~ M2_base across all uncached seeds in ONE vLLM boot
    # Reuse identical Round-1 prefix cache from ForkCompile-Default when present (exact same prompts, seed, max_new_tokens=640, temp=1.0)!
    rejected_by_seed: dict[int, list[dict[str, Any]]] = {}
    uncached_rejected: list[int] = []
    default_r1_dir = Path("results/adapters/default_v1")
    for s in pending_seeds:
        rf = cache_dir / f"rejected_m2base_{tags_by_seed[s]}_{cfg_sig}.pt"
        if rf.exists():
            obj = torch.load(rf, map_location="cpu", weights_only=False)
            rejected_by_seed[s] = obj["seqs"] if isinstance(obj, dict) else obj
            gsec = float(obj.get("gen_sec", 0.0)) if isinstance(obj, dict) else 0.0
            if gsec > 0.0:
                trackers_dpo[s].record_stage("prefix_gen", gsec)
            continue
        reused_r1 = None
        if args.n_prefixes == 256 and args.max_new_tokens == 640:
            for cand_name in (f"cache_r1_{args.scale}_s{s}.pt", f"cache_r1_{args.scale.lower()}_s{s}.pt"):
                cand_f = default_r1_dir / cand_name
                if cand_f.exists():
                    reused_r1 = cand_f
                    break
        if reused_r1 is not None:
            obj = torch.load(reused_r1, map_location="cpu", weights_only=False)
            raw_seqs = obj.get("seqs", []) if isinstance(obj, dict) else []
            if len(raw_seqs) >= 128:
                rejected_by_seed[s] = [
                    {k: seq[k] for k in ("ids", "p_len", "g_len", "prompt_idx") if k in seq}
                    for seq in raw_seqs
                ]
                gsec = float((obj.get("timing") or {}).get("prefix_gen_sec", 0.0))
                if gsec > 0.0:
                    trackers_dpo[s].record_stage("prefix_gen", gsec)
                print(f"[Step 15 s{s}] Reused M2_base rejected prefixes from {reused_r1} ({len(rejected_by_seed[s])} seqs)", flush=True)
                continue
        uncached_rejected.append(s)

    if uncached_rejected:
        t0 = _time.perf_counter()
        groups = [{"prompts": prompts_by_seed[s], "seed": s} for s in uncached_rejected]
        m2_max_seqs = 256 if (_is_large_model(args.m2_base) and get_gpu_profile().is_80gb_class) else (64 if _is_large_model(args.m2_base) else 512)
        grouped_rejected = generate_unlabeled_prefixes_vllm_grouped(
            args.m2_base, groups, revision=args.m2_revision, max_new_tokens=args.max_new_tokens,
            temperature=1.0, top_p=0.95, stop=gen_stop, max_num_seqs=m2_max_seqs,
        )
        gen_sec_each = (_time.perf_counter() - t0) / len(uncached_rejected)
        for s, seqs_s in zip(uncached_rejected, grouped_rejected):
            rejected_by_seed[s] = seqs_s
            trackers_dpo[s].record_stage("prefix_gen", gen_sec_each)
            rf = cache_dir / f"rejected_m2base_{tags_by_seed[s]}_{cfg_sig}.pt"
            _atomic_torch_save({"seqs": seqs_s, "gen_sec": gen_sec_each}, rf)
        _cleanup_gpu()

    # 3. Fit Rank-1 LoRA SFT & DPO for ALL seeds in ONE student model load!
    from src.eval_harness.gpu_profile import is_hybrid_or_vlm_model

    prof = get_gpu_profile()
    is_4b_m2 = (not _is_mid_or_large_model(args.m2_base)) and any(tok in args.m2_base.lower() for tok in ("4b", "3b"))
    is_hyb_m2 = is_hybrid_or_vlm_model(args.m2_base)
    force_gc = os.environ.get("RLVR_FORCE_GRAD_CKPT", "").strip() == "1"
    if prof.is_80gb_class and _is_mid_or_large_model(args.m2_base) and not _is_large_model(args.m2_base) and not is_hyb_m2:
        # Non-hybrid 7B-8B fits in ~41GB without grad checkpointing on 80GB (1.35x-1.45x faster!).
        use_grad_ckpt = bool(force_gc)
        sft_mb = 8
        dpo_mb = 4
    else:
        use_grad_ckpt = bool(
            args.grad_checkpointing
            or _is_large_model(args.m2_base)
            or (not prof.is_80gb_class and _is_mid_or_large_model(args.m2_base))
            or (prof.gpu_total_gb < 30.0 and is_4b_m2)
        )
        if prof.is_80gb_class:
            sft_mb = 4 if _is_large_model(args.m2_base) else 16
            dpo_mb = 2 if _is_large_model(args.m2_base) else 8
        elif _is_large_model(args.m2_base):
            sft_mb = min(args.micro_batch_size, 2)
            dpo_mb = 1
        elif _is_mid_or_large_model(args.m2_base) or is_4b_m2:
            sft_mb = args.micro_batch_size
            dpo_mb = max(1, args.micro_batch_size // 2)
        else:
            # <=2B models (0.6B/1.7B) use <12GB on 24GB L4 without grad checkpointing -> 2x faster exact micro-batching
            sft_mb = max(args.micro_batch_size, 8)
            dpo_mb = max(args.micro_batch_size, 4)

    student = load_text_causal_lm(
        args.m2_base, revision=args.m2_revision, device=args.device, dtype=torch.bfloat16
    )
    for p in student.parameters():
        p.requires_grad = False
    adapters = attach_rank_adapters(student, rank=1)

    sft_summaries: dict[int, dict[str, Any]] = {}
    dpo_summaries: dict[int, dict[str, Any]] = {}
    sft_pts: dict[int, Path] = {}
    dpo_pts: dict[int, Path] = {}
    n_pairs_by_seed: dict[int, int] = {}

    for s in pending_seeds:
        tag = tags_by_seed[s]
        chosen_by_pidx = {int(seq.get("prompt_idx", i)): seq for i, seq in enumerate(chosen_by_seed[s])}
        rejected_by_pidx = {int(seq.get("prompt_idx", i)): seq for i, seq in enumerate(rejected_by_seed[s])}
        common_pidxs = sorted(set(chosen_by_pidx.keys()) & set(rejected_by_pidx.keys()))
        if not common_pidxs:
            raise ValueError(f"No overlapping prompt_idx between chosen and rejected rollouts for seed {s}.")
        dpo_chosen = [chosen_by_pidx[i] for i in common_pidxs]
        dpo_rejected = [rejected_by_pidx[i] for i in common_pidxs]
        n_pairs_by_seed[s] = len(common_pidxs)
        print(f"[Step 15 s{s}] Aligned {len(common_pidxs)} DPO (chosen, rejected) pairs by exact prompt_idx.", flush=True)

        sft_pts[s] = adapter_dir / f"rank1_sft_{tag}.pt"
        dpo_pts[s] = adapter_dir / f"rank1_dpo_{tag}.pt"
        sft_summaries[s] = fit_rank1_offline_sft(
            student, adapters, chosen_by_seed[s], pad_token_id=pad_id, epochs=args.epochs,
            batch_size=args.batch_size, micro_batch_size=sft_mb, lr=args.sft_lr,
            grad_checkpointing=use_grad_ckpt, seed=s, device=args.device,
            save_path=sft_pts[s], tracker=trackers_sft[s],
        )
        print(f"[Step 15 s{s}] Rank-1 SFT fit done: {sft_summaries[s]}", flush=True)

        dpo_summaries[s] = fit_rank1_offline_dpo(
            student, adapters, dpo_chosen, dpo_rejected, pad_token_id=pad_id, beta=args.dpo_beta,
            epochs=args.epochs, batch_size=args.batch_size, micro_batch_size=dpo_mb, lr=args.dpo_lr,
            grad_checkpointing=use_grad_ckpt, seed=s, device=args.device,
            save_path=dpo_pts[s], tracker=trackers_dpo[s],
        )
        print(f"[Step 15 s{s}] Rank-1 DPO fit done: {dpo_summaries[s]}", flush=True)

    del student, adapters
    _cleanup_gpu()

    # Finalize compute summaries BEFORE vLLM evaluation so eval wall-clock is excluded and seeds don't overlap.
    sft_computes: dict[int, dict[str, Any]] = {}
    dpo_computes: dict[int, dict[str, Any]] = {}
    for s in pending_seeds:
        for tr in (trackers_sft[s], trackers_dpo[s]):
            e2e = (
                float(tr.stage_seconds.get("prefix_gen", 0.0))
                + float(tr.stage_seconds.get("logit_cache", 0.0))
                + float(tr.stage_seconds.get("adapter_fit", 0.0))
            )
            tr._prior_wall_sec = 0.0
            tr._started_at = _time.perf_counter() - e2e
        sft_computes[s] = trackers_sft[s].summary()
        dpo_computes[s] = trackers_dpo[s].summary()
        # Append ledger BEFORE vLLM evaluation so ledger wall/GPU hours match `compute` and exclude eval!
        trackers_sft[s].append_ledger(args.ledger)
        trackers_dpo[s].append_ledger(args.ledger)

    # 4. Evaluate ALL seeds' SFT & DPO Rank-1 baselines in ONE single-session vLLM call (with crash-safe incremental save!)
    partial_path = (
        Path(f"{args.out_prefix}.partial_variants.json")
        if args.out_prefix
        else Path(args.output).with_suffix(".partial_variants.json")
    )
    eval_res: dict[str, dict[str, Any]] = {}
    if partial_path.exists():
        try:
            eval_res = json.loads(partial_path.read_text(encoding="utf-8"))
        except Exception:
            eval_res = {}
    variants: list[tuple[str, list[AdapterSpec], int]] = []
    for s in pending_seeds:
        for vk, pt_f in ((f"s{s}__rank1_offline_sft", sft_pts[s]), (f"s{s}__rank1_offline_dpo", dpo_pts[s])):
            if vk not in eval_res or any(b not in eval_res[vk] for b in args.suites):
                variants.append((vk, [AdapterSpec(path=str(pt_f), scale=1.0)], s))
    eval_max_len = args.max_model_len or (
        max(3072, recommend_max_model_len(args.suites, model_id=args.m2_base)) if args.prompt_mode == "math_4shot" else None
    )
    if variants:
        def _on_off_done(vn: str, vb: dict[str, Any]) -> None:
            eval_res[vn] = vb
            atomic_write_json(partial_path, eval_res)

        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            revision=args.m2_revision,
            variants=variants,
            suites=args.suites,
            prompt_mode=args.prompt_mode,
            seed=pending_seeds[0],
            max_model_len=eval_max_len,
            max_lora_rank=8,
            max_loras=max(6, min(16, len(variants))),
            on_variant_done=_on_off_done,
            release_gpu_when_generated=True,
        )

    for s in pending_seeds:
        payload: dict[str, Any] = {
            "m1_rl": args.m1_rl,
            "m2_base": args.m2_base,
            "scale": args.scale,
            "seed": s,
            "n_prefixes": args.n_prefixes,
            "n_dpo_pairs_aligned": n_pairs_by_seed[s],
            "prompt_mode": args.prompt_mode,
            "train": {
                "rank1_offline_sft": sft_summaries[s],
                "rank1_offline_dpo": dpo_summaries[s],
            },
            "compute": {
                "rank1_offline_sft": sft_computes[s],
                "rank1_offline_dpo": dpo_computes[s],
            },
            "variants": {
                "rank1_offline_sft": eval_res[f"s{s}__rank1_offline_sft"],
                "rank1_offline_dpo": eval_res[f"s{s}__rank1_offline_dpo"],
            },
        }
        out_p = _out_path_for(s)
        atomic_write_json(out_p, payload)
        print(f"[Step 15 s{s}] Saved matched-data offline Rank-1 baselines -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
