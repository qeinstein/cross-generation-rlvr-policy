#!/usr/bin/env python3
"""Step 20 — 2-Panel Mechanism Sweeps: Adapter Rank r & Unlabeled Prefix Budget N (Phase 8).

Runs both sweeps with maximum cache & model reuse (zero redundant reloads or teacher scoring):
  1. Adapter Rank Sweep r in {1, 2, 4, 8, 16, 32} on the same 256 cached prefixes + teacher logits,
     unwrapping & re-attaching LoRA in-place on ONE single loaded student model.
  2. Unlabeled Prefix Budget Sweep N in {32, 64, 128, 256, 512, 1024} at fixed Rank-1 by generating
     & caching 1024 prefixes ONCE and slicing [:N] (reusing rank_r1.pt for N=256).
  3. Evaluates Base + all sweep adapters in ONE single persistent multi-LoRA vLLM session on
     MATH-500, AMC23 (k=64), and MMLU-500.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.default_recipe import DEFAULT_CONFIG
from src.compiler.offline_compiler import (
    cache_m2_topk_batched,
    cache_teacher_at_topidx_batched,
    fit_rank_adapter_kl,
    generate_unlabeled_prefixes_vllm,
    load_text_causal_lm,
    load_unlabeled_math_calibration_prompts,
)
from src.compiler.rank_adapter import RankKLinear, attach_rank_adapters
from src.compiler.targets import build_target_probs
from src.eval_harness.gpu_profile import is_14b_plus_model, is_mid_7b_9b_model, recommend_compile_limits
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _is_mid_or_large(model_id: str) -> bool:
    return is_mid_7b_9b_model(model_id) or is_14b_plus_model(model_id)


def _is_14b_or_larger(model_id: str) -> bool:
    return is_14b_plus_model(model_id)


def _unwrap_rank_adapters_inplace(model: torch.nn.Module) -> None:
    """Restore raw base nn.Linear modules in-place so a new rank can be attached with zero model reload."""
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, RankKLinear):
                setattr(module, child_name, child.base)


def _ensure_cached_pool(
    *,
    m1_base: str,
    m1_rl: str,
    m2_base: str,
    n_total: int,
    seed: int,
    cache_path: Path,
    shared_vocab: int,
    tok_m2,
    cache_batch_size: int,
    device: str,
) -> list[dict[str, Any]]:
    if cache_path.exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        seqs = obj["seqs"] if isinstance(obj, dict) else obj
        req_n = obj.get("requested_n", 0) if isinstance(obj, dict) else 0
        if req_n >= n_total or len(seqs) >= int(0.95 * n_total):
            return seqs

    prompts = load_unlabeled_math_calibration_prompts(n_total, seed=seed, prompt_mode="base", tokenizer=tok_m2)
    lim = recommend_compile_limits(
        m1_base, m2_base, requested_micro_bs=8, requested_cache_bs=cache_batch_size, requested_grad_ckpt=False
    )
    seqs = generate_unlabeled_prefixes_vllm(
        m2_base,
        prompts,
        seed=seed,
        max_new_tokens=DEFAULT_CONFIG.max_new_tokens,
        max_num_seqs=int(lim["vllm_max_num_seqs"]),
    )
    _cleanup_gpu()

    m2_mdl = load_text_causal_lm(m2_base, device=device, dtype=torch.bfloat16)
    cache_m2_topk_batched(
        m2_mdl,
        seqs,
        shared_vocab=shared_vocab,
        top_k=DEFAULT_CONFIG.top_k,
        pad_token_id=int(tok_m2.pad_token_id),
        batch_size=int(lim["cache_bs_m2"]),
        softmax_chunk=int(lim["softmax_chunk"]),
        device=device,
    )
    del m2_mdl
    _cleanup_gpu()

    raw_eos = tok_m2.eos_token_id
    eos_id = int(raw_eos[0]) if isinstance(raw_eos, (list, tuple)) else (int(raw_eos) if raw_eos is not None else 0)
    raw_pad = tok_m2.pad_token_id
    pad_id_local = int(raw_pad[0]) if isinstance(raw_pad, (list, tuple)) else (int(raw_pad) if raw_pad is not None else eos_id)
    t_bs = int(lim["cache_bs_m1"])
    t_chunk = int(lim["softmax_chunk"])
    cache_teacher_at_topidx_batched(
        m1_base,
        seqs,
        key="lp_m1_base",
        shared_vocab=shared_vocab,
        eos_token_id=eos_id,
        pad_token_id=pad_id_local,
        batch_size=t_bs,
        softmax_chunk=t_chunk,
        device=device,
    )
    cache_teacher_at_topidx_batched(
        m1_rl,
        seqs,
        key="lp_m1_rl",
        shared_vocab=shared_vocab,
        eos_token_id=eos_id,
        pad_token_id=pad_id_local,
        batch_size=t_bs,
        softmax_chunk=t_chunk,
        device=device,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        torch.save({"requested_n": n_total, "seqs": seqs}, tmp_p)
        os.replace(tmp_p, cache_path)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 20: Adapter Rank & Prefix Budget Mechanism Sweeps.")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="e.g. 4B or 8B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--prefix-budgets", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument("--run-rank-sweep", action="store_true")
    parser.add_argument("--run-prefix-sweep", action="store_true")
    parser.add_argument("--suites", nargs="+", default=["math500", "amc23", "mmlu_500"])
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--work-dir", default="results/adapters/step20_sweeps")
    parser.add_argument(
        "--reuse-base-eval-json",
        nargs="+",
        default=None,
        help="Optional existing eval JSON path(s) whose base_eval / variants.base suites are reused",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from src.eval_harness.benchmarks import canonical_suite_name
    args.suites = [canonical_suite_name(s) for s in args.suites]

    if not args.run_rank_sweep and not args.run_prefix_sweep:
        args.run_rank_sweep = True
        args.run_prefix_sweep = True

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    work_dir = Path(args.work_dir) / f"{args.scale.lower()}_s{args.seed}"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lim = recommend_compile_limits(
        args.m1_base,
        args.m2_base,
        requested_micro_bs=args.micro_batch_size,
        requested_cache_bs=args.cache_batch_size,
        requested_grad_ckpt=args.grad_checkpointing,
    )
    use_grad_ckpt = bool(lim["grad_ckpt"])
    eff_mbs = int(lim["micro_bs"])

    tok_m1 = AutoTokenizer.from_pretrained(args.m1_base, trust_remote_code=True)
    tok_m2 = AutoTokenizer.from_pretrained(args.m2_base, trust_remote_code=True)
    raw_m2_eos = tok_m2.eos_token_id
    m2_eos_scalar = int(raw_m2_eos[0]) if isinstance(raw_m2_eos, (list, tuple)) else (int(raw_m2_eos) if raw_m2_eos is not None else 0)
    if tok_m2.pad_token_id is None:
        tok_m2.pad_token_id = m2_eos_scalar
    shared_vocab = min(len(tok_m1), len(tok_m2))
    pad_id = int(tok_m2.pad_token_id[0]) if isinstance(tok_m2.pad_token_id, (list, tuple)) else int(tok_m2.pad_token_id)

    n_needed = max(args.prefix_budgets) if args.run_prefix_sweep else DEFAULT_CONFIG.n_prefixes_r1
    pool_seqs = _ensure_cached_pool(
        m1_base=args.m1_base,
        m1_rl=args.m1_rl,
        m2_base=args.m2_base,
        n_total=n_needed,
        seed=args.seed,
        cache_path=work_dir / f"pool_{n_needed}.pt",
        shared_vocab=shared_vocab,
        tok_m2=tok_m2,
        cache_batch_size=args.cache_batch_size,
        device=args.device,
    )

    report: dict[str, Any] = {
        "scale": args.scale,
        "seed": args.seed,
        "m1_base": args.m1_base,
        "m1_rl": args.m1_rl,
        "m2_base": args.m2_base,
        "rank_sweep": {},
        "prefix_sweep": {},
    }
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text())
        except Exception:
            pass
    report.setdefault("rank_sweep", {})
    report.setdefault("prefix_sweep", {})

    missing_ranks = [
        r for r in args.ranks
        if args.run_rank_sweep and (not (work_dir / f"rank_r{r}.pt").exists() or f"rank_r{r}" not in report["rank_sweep"])
    ]
    missing_n = [
        n for n in args.prefix_budgets
        if args.run_prefix_sweep and (not (work_dir / f"prefix_n{n}.pt").exists() or f"prefix_n{n}" not in report["prefix_sweep"])
    ]

    # Fit ALL missing ranks & prefix budgets in ONE single student model load!
    if missing_ranks or missing_n:
        student = load_text_causal_lm(args.m2_base, device=args.device, dtype=torch.bfloat16)
        for p in student.parameters():
            p.requires_grad = False

        if missing_ranks:
            seqs_256 = pool_seqs[: DEFAULT_CONFIG.n_prefixes_r1]
            targets_256, _ = build_target_probs(
                seqs_256,
                shift_mode="raw_rl",
                mask_mode="fork",
                fork_frac=DEFAULT_CONFIG.fork_frac,
                clip_val=DEFAULT_CONFIG.clip_val,
                seed=args.seed,
            )
            for r in missing_ranks:
                ad_pt = work_dir / f"rank_r{r}.pt"
                vname = f"rank_r{r}"
                adapters = attach_rank_adapters(student, rank=r)
                fit = fit_rank_adapter_kl(
                    student,
                    adapters,
                    seqs_256,
                    targets_256,
                    shared_vocab=shared_vocab,
                    pad_token_id=pad_id,
                    epochs=DEFAULT_CONFIG.epochs_r1,
                    batch_size=DEFAULT_CONFIG.batch_size,
                    micro_batch_size=eff_mbs,
                    lr=DEFAULT_CONFIG.base_lr,
                    eta_min=DEFAULT_CONFIG.eta_min,
                    grad_clip=DEFAULT_CONFIG.grad_clip,
                    grad_checkpointing=use_grad_ckpt,
                    seed=args.seed,
                    device=args.device,
                    save_path=ad_pt,
                    warm_start=False,
                    auto_lr=True,
                    ref_key="lp_m2",
                    warmup_frac=DEFAULT_CONFIG.warmup_frac,
                    restore_best_epoch=True,
                )
                report["rank_sweep"][vname] = {"rank": r, "adapter_bytes": int(ad_pt.stat().st_size), "fit": fit}
                atomic_write_json(out_path, report)
                _unwrap_rank_adapters_inplace(student)
                del adapters
                _cleanup_gpu()

        if missing_n:
            adapters = attach_rank_adapters(student, rank=1)
            for n_pref in missing_n:
                ad_pt = work_dir / f"prefix_n{n_pref}.pt"
                # Reuse rank_r1.pt directly for N=256 (mathematically identical!)
                if n_pref == DEFAULT_CONFIG.n_prefixes_r1 and (work_dir / "rank_r1.pt").exists():
                    shutil.copy2(work_dir / "rank_r1.pt", ad_pt)
                    report["prefix_sweep"][f"prefix_n{n_pref}"] = {
                        "n_prefixes": min(n_pref, len(pool_seqs)),
                        "reused_from": "rank_r1.pt",
                    }
                    atomic_write_json(out_path, report)
                    continue
                sub = pool_seqs[: min(n_pref, len(pool_seqs))]
                t_sub, _ = build_target_probs(
                    sub,
                    shift_mode="raw_rl",
                    mask_mode="fork",
                    fork_frac=DEFAULT_CONFIG.fork_frac,
                    clip_val=DEFAULT_CONFIG.clip_val,
                    seed=args.seed,
                )
                fit = fit_rank_adapter_kl(
                    student,
                    adapters,
                    sub,
                    t_sub,
                    shared_vocab=shared_vocab,
                    pad_token_id=pad_id,
                    epochs=DEFAULT_CONFIG.epochs_r1,
                    batch_size=min(DEFAULT_CONFIG.batch_size, max(4, len(sub) // 2)),
                    micro_batch_size=min(eff_mbs, max(4, len(sub) // 2)),
                    lr=DEFAULT_CONFIG.base_lr,
                    eta_min=DEFAULT_CONFIG.eta_min,
                    grad_clip=DEFAULT_CONFIG.grad_clip,
                    grad_checkpointing=use_grad_ckpt,
                    seed=args.seed,
                    device=args.device,
                    save_path=ad_pt,
                    warm_start=False,
                    auto_lr=True,
                    ref_key="lp_m2",
                    warmup_frac=DEFAULT_CONFIG.warmup_frac,
                    restore_best_epoch=True,
                )
                report["prefix_sweep"][f"prefix_n{n_pref}"] = {"n_prefixes": len(sub), "fit": fit}
                atomic_write_json(out_path, report)
            del adapters
        del student
        _cleanup_gpu()

    # Reuse already-evaluated Base suites across one or more reference JSONs (e.g. Step 5/14 + Step 17 MMLU-500!)
    reused_base: dict[str, Any] = {}
    if args.reuse_base_eval_json:
        ref_paths = args.reuse_base_eval_json if isinstance(args.reuse_base_eval_json, list) else [args.reuse_base_eval_json]
        for ref_s in ref_paths:
            if not ref_s or not Path(ref_s).exists():
                continue
            try:
                ref_doc = json.loads(Path(ref_s).read_text(encoding="utf-8"))
                ref_meta = ref_doc.get("meta", {})
                ref_models = ref_doc.get("models", {})
                ref_m2 = ref_meta.get("m2_base") or ref_models.get("m2_base")
                if ref_m2 == args.m2_base and ref_meta.get("prompt_mode", "base") == "base":
                    cand = ref_doc.get("base_eval") or (ref_doc.get("variants") or {}).get("base") or {}
                    for b in args.suites:
                        if b in cand and b not in reused_base:
                            reused_base[b] = cand[b]
            except Exception as e:
                print(f"[Step 20] Ignoring --reuse-base-eval-json {ref_s} ({e})", flush=True)
        if reused_base:
            print(f"[Step 20] Reusing base_eval for {sorted(reused_base)}", flush=True)

    missing_base_suites = [b for b in args.suites if b not in reused_base]
    variants_to_eval: list[tuple[str, list[AdapterSpec]]] = []
    if not reused_base:
        variants_to_eval.append(("base", []))
    if args.run_rank_sweep:
        for r in args.ranks:
            variants_to_eval.append((f"rank_r{r}", [AdapterSpec(path=str(work_dir / f"rank_r{r}.pt"), scale=1.0)]))
    if args.run_prefix_sweep:
        for n_pref in args.prefix_budgets:
            if args.run_rank_sweep and n_pref == DEFAULT_CONFIG.n_prefixes_r1 and 1 in args.ranks:
                continue  # Identical to rank_r1; copied in report below to avoid duplicate eval!
            variants_to_eval.append((f"prefix_n{n_pref}", [AdapterSpec(path=str(work_dir / f"prefix_n{n_pref}.pt"), scale=1.0)]))

    expected_vnames = ["base"] + [v for v, _ in variants_to_eval if v != "base"]
    if args.run_rank_sweep and args.run_prefix_sweep and 1 in args.ranks and DEFAULT_CONFIG.n_prefixes_r1 in args.prefix_budgets:
        expected_vnames.append(f"prefix_n{DEFAULT_CONFIG.n_prefixes_r1}")
    existing_vars = dict(report.get("variants", {}))
    if reused_base:
        existing_vars.setdefault("base", {}).update(reused_base)
    pending_vars = [
        (vn, ads)
        for vn, ads in variants_to_eval
        if vn not in existing_vars or any(b not in existing_vars[vn] for b in args.suites)
    ]
    if not pending_vars and not missing_base_suites:
        print(f"[Step 20] All sweep variants & suites already complete in {out_path}; skipping eval.", flush=True)
        return

    report.setdefault("variants", existing_vars)
    report["sweep_rounds"] = 1
    report["sweep_note"] = "1-round mechanism sweep (does not trigger Round-2 moving anchor)"

    def _on_s20_done(vn: str, vb: dict[str, Any]) -> None:
        report["variants"].setdefault(vn, {}).update(vb)
        if vn == "rank_r1" and args.run_rank_sweep and args.run_prefix_sweep and 1 in args.ranks and DEFAULT_CONFIG.n_prefixes_r1 in args.prefix_budgets:
            report["variants"][f"prefix_n{DEFAULT_CONFIG.n_prefixes_r1}"] = report["variants"]["rank_r1"]
        atomic_write_json(out_path, report)

    max_r = max(8, max(args.ranks) if args.run_rank_sweep else 8)
    if pending_vars:
        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            variants=pending_vars,
            suites=args.suites,
            prompt_mode="base",
            seed=args.seed,
            max_lora_rank=max_r,
            max_loras=min(16, max(1, len(pending_vars))),
            on_variant_done=_on_s20_done,
            release_gpu_when_generated=(not (reused_base and missing_base_suites)),
        )
    if reused_base:
        base_res = dict(reused_base)
        if missing_base_suites and any(b not in report["variants"].get("base", {}) for b in missing_base_suites):
            extra_base = evaluate_variants_single_vllm_session(
                base_model=args.m2_base,
                variants=[("base", [])],
                suites=missing_base_suites,
                prompt_mode="base",
                seed=args.seed,
                release_gpu_when_generated=True,
            )["base"]
            base_res.update(extra_base)
        report["variants"].setdefault("base", {}).update(base_res)
    if args.run_rank_sweep and args.run_prefix_sweep and 1 in args.ranks and DEFAULT_CONFIG.n_prefixes_r1 in args.prefix_budgets and "rank_r1" in report["variants"]:
        report["variants"][f"prefix_n{DEFAULT_CONFIG.n_prefixes_r1}"] = report["variants"]["rank_r1"]
    atomic_write_json(out_path, report)
    print(f"[Step 20] Saved mechanism sweeps -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
