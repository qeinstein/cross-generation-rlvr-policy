"""Step 5 verification runner for the locked zero-tuning ForkCompile-Default algorithm.

Compiles a single pure Rank-1 (r=1, alpha=1.0) adapter using `compile_fork_default`
(automatic 1R vs 2R Proximal Moving Anchor from Step-0 median(|Delta_RL|_fork) < 0.25)
and evaluates Base + ForkCompile-Default on full MATH-500 (N=500, k=8), Hard L4-5 Pass@32
(N=262, k=32), and AMC23 (N=40, k=64) with zero missing cells.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compiler.default_recipe import (
    ALLTOK_RAW_ARM,
    DEFAULT_CONFIG,
    compile_alltok_raw_arm_multiseed,
    compile_fork_default_multiseed,
)
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import (
    atomic_update_json,
    atomic_write_json,
    evaluate_variants_single_vllm_session,
    slice_variant_shard,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ForkCompile-Default with zero missing cells (Step 5).")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="e.g. 0.6B, 1.7B, 4B")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "math500_hard_p32", "amc23"])
    parser.add_argument("--domain", default="math", choices=["math", "code"])
    parser.add_argument("--prompt-mode", default="base", choices=["base", "instruct", "math_4shot"])
    parser.add_argument("--m1-revision", default=None)
    parser.add_argument("--m2-revision", default=None)
    parser.add_argument("--m1-rl-adapter", default=None)
    parser.add_argument("--out-prefix", default="step5_default")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--eval-max-new-tokens", type=int, default=None, help="Optional max_new_tokens override for eval suites")
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--cache-batch-size", type=int, default=24)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--adapter-dir", default="results/adapters/default_v1")
    parser.add_argument("--reuse-r1-cache-dir", default="", help="Optional dir containing cache_{scale}_s{seed}.pt")
    parser.add_argument("--reuse-base-eval-json", default=None, help="Optional existing eval JSON whose matching base_eval suites are reused")
    parser.add_argument("--variant-shard", default=None, help="Optional 'K/N' (1-indexed) shard of pending eval variants for 2-GPU data parallelism")
    parser.add_argument("--out-dir", default="results/evals")
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    parser.add_argument(
        "--alltok-raw-arm",
        action="store_true",
        help="Also fit + evaluate the AllTok-raw comparison arm (locked R1 fit, every token shifted) per seed; "
        "results go to the 'alltok_raw_compile' / 'alltok_raw_eval' keys of the same per-seed JSON",
    )
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[int, dict] = {}
    adapter_paths: dict[int, Path] = {}
    cache_r1_by_seed: dict[int, Path] = {}

    # Stage 1: Compile ForkCompile-Default for every missing seed (batched across seeds -> 3x fewer model loads!)
    pending_compile_specs: list[dict] = []
    for seed in args.seeds:
        out_path = out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{seed}.json"
        if out_path.exists():
            rep = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            rep = {
                "meta": {
                    "scale": args.scale,
                    "seed": seed,
                    "domain": args.domain,
                    "prompt_mode": args.prompt_mode,
                    "m1_base": args.m1_base,
                    "m1_rl": args.m1_rl,
                    "m2_base": args.m2_base,
                    "m1_revision": args.m1_revision,
                    "m2_revision": args.m2_revision,
                    "m1_rl_adapter": args.m1_rl_adapter,
                    "config": DEFAULT_CONFIG.to_dict(),
                },
            }
        reports[seed] = rep

        ad_path = adapter_dir / f"fork_default_{args.scale.lower()}_s{seed}.pt"
        adapter_paths[seed] = ad_path

        if "compile" not in rep or not ad_path.exists():
            reuse_r1 = None
            if args.reuse_r1_cache_dir:
                cand = Path(args.reuse_r1_cache_dir) / f"cache_{args.scale}_s{seed}.pt"
                if cand.exists():
                    reuse_r1 = cand
            cache_r1 = reuse_r1 or (adapter_dir / f"cache_r1_{args.scale}_s{seed}.pt")
            cache_r1_by_seed[seed] = cache_r1
            cache_r2 = adapter_dir / f"cache_r2_{args.scale}_s{seed}.pt"
            pending_compile_specs.append(
                {
                    "seed": seed,
                    "save_path": ad_path,
                    "cache_r1_path": cache_r1,
                    "cache_r2_path": cache_r2,
                }
            )

    if pending_compile_specs:
        compiled_map = compile_fork_default_multiseed(
            m1_base=args.m1_base,
            m1_rl=args.m1_rl,
            m2_base=args.m2_base,
            seed_specs=pending_compile_specs,
            scale=args.scale,
            config=DEFAULT_CONFIG,
            domain=args.domain,
            m1_revision=args.m1_revision,
            m2_revision=args.m2_revision,
            m1_rl_adapter_path=args.m1_rl_adapter,
            prompt_mode=args.prompt_mode,
            micro_batch_size=args.micro_batch_size,
            cache_batch_size=args.cache_batch_size,
            grad_checkpointing=args.grad_checkpointing,
            ledger_path=args.ledger,
        )
        for seed, comp in compiled_map.items():
            out_path = out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{seed}.json"
            reports[seed]["compile"] = comp
            atomic_write_json(out_path, reports[seed])
            print(
                f"[Step5 {args.scale} s{seed}] rounds={comp['rounds_executed']} "
                f"(med_d_rl={comp['shift_diagnostics']['median_abs_delta_rl_forks']:.4f}, "
                f"auto_r2={comp['auto_triggered_round2']}) | "
                f"e2e={comp['compute']['offline_e2e_sec']:.1f}s",
                flush=True,
            )

    # Stage 1b: AllTok-raw comparison arm (reuses the Round-1 prefix cache when it exists)
    arm_paths: dict[int, Path] = {}
    if args.alltok_raw_arm:
        arm_specs: list[dict] = []
        for seed in args.seeds:
            arm_paths[seed] = adapter_dir / f"alltok_raw_{args.scale.lower()}_s{seed}.pt"
            if "alltok_raw_compile" in reports[seed] and arm_paths[seed].exists():
                continue
            cache_r1 = cache_r1_by_seed.get(seed)
            if cache_r1 is None:
                cand = Path(args.reuse_r1_cache_dir) / f"cache_{args.scale}_s{seed}.pt" if args.reuse_r1_cache_dir else None
                cache_r1 = cand if cand is not None and cand.exists() else adapter_dir / f"cache_r1_{args.scale}_s{seed}.pt"
            arm_specs.append({"seed": seed, "save_path": arm_paths[seed], "cache_r1_path": cache_r1,
                              "_cache_preexisting": cache_r1.exists()})
        if arm_specs:
            arm_map = compile_alltok_raw_arm_multiseed(
                m1_base=args.m1_base,
                m1_rl=args.m1_rl,
                m2_base=args.m2_base,
                seed_specs=arm_specs,
                scale=args.scale,
                config=DEFAULT_CONFIG,
                domain=args.domain,
                m1_revision=args.m1_revision,
                m2_revision=args.m2_revision,
                m1_rl_adapter_path=args.m1_rl_adapter,
                prompt_mode=args.prompt_mode,
                micro_batch_size=args.micro_batch_size,
                cache_batch_size=args.cache_batch_size,
                grad_checkpointing=args.grad_checkpointing,
                ledger_path=args.ledger,
            )
            for sp in arm_specs:
                seed = sp["seed"]
                comp = dict(arm_map[seed])
                # Prefixes are shared with the default adapter only when its R1 cache was still on disk; a
                # regenerated cache uses the same prompts and sampling seed, but vLLM sampling is not
                # guaranteed bit-identical across runs.
                comp["prefixes_shared_with_default"] = bool(sp["_cache_preexisting"])
                reports[seed]["alltok_raw_compile"] = comp
                atomic_write_json(out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{seed}.json", reports[seed])
                print(f"[Step5 {args.scale} s{seed}] {ALLTOK_RAW_ARM} fit done "
                      f"(shared prefixes={comp['prefixes_shared_with_default']})", flush=True)

    # Stage 2: Group pending variants by their exact missing suite tuple so partial resumes (e.g. adding
    # AllTok-raw to completed Step-5 math JSONs) never re-evaluate or overwrite already-finished suites.
    pending_by_suites: dict[tuple[str, ...], list[tuple[str, list[AdapterSpec], int]]] = {}
    any_base = next(
        (
            reports[s]["base_eval"]
            for s in args.seeds
            if "base_eval" in reports[s] and all(b in reports[s]["base_eval"] for b in args.benchmarks)
        ),
        None,
    )
    if any_base is None and args.reuse_base_eval_json and Path(args.reuse_base_eval_json).exists():
        try:
            ref_doc = json.loads(Path(args.reuse_base_eval_json).read_text(encoding="utf-8"))
            ref_meta = ref_doc.get("meta", {})
            if (
                ref_meta.get("m2_base") == args.m2_base
                and ref_meta.get("m2_revision") == args.m2_revision
                and ref_meta.get("prompt_mode", "base") == args.prompt_mode
                and args.eval_max_new_tokens is None
            ):
                cand = ref_doc.get("base_eval", {})
                if all(b in cand for b in args.benchmarks):
                    any_base = {b: cand[b] for b in args.benchmarks}
                    print(f"[Step5 {args.scale}] Reusing base_eval from {args.reuse_base_eval_json}", flush=True)
        except Exception as e:
            print(f"[Step5 {args.scale}] Ignoring --reuse-base-eval-json ({e})", flush=True)
    if any_base is None:
        base_missing = tuple(
            b for b in args.benchmarks if any(b not in reports[s].get("base_eval", {}) for s in args.seeds)
        )
        if base_missing:
            pending_by_suites.setdefault(base_missing, []).append(("__base__", [], args.seeds[0]))
    else:
        for s in args.seeds:
            out_p = out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{s}.json"
            reports[s]["base_eval"] = any_base
            atomic_update_json(out_p, lambda cur, _b=any_base, _r=reports[s]: {**_r, **cur, "base_eval": _b})

    seed_by_vname: dict[str, tuple[int, str]] = {}
    eval_keys = ["eval"] + (["alltok_raw_eval"] if args.alltok_raw_arm else [])
    for s in args.seeds:
        for key in eval_keys:
            existing = reports[s].get(key, {})
            miss = tuple(b for b in args.benchmarks if b not in existing)
            if miss:
                vname = f"s{s}_default" if key == "eval" else f"s{s}_alltok_raw"
                ad = adapter_paths[s] if key == "eval" else arm_paths[s]
                seed_by_vname[vname] = (s, key)
                pending_by_suites.setdefault(miss, []).append(
                    (vname, [AdapterSpec(path=str(ad), scale=DEFAULT_CONFIG.alpha)], s)
                )

    if not pending_by_suites:
        print(f"[Step5 {args.scale}] All evaluations already complete!", flush=True)
        return

    def _on_done(vname: str, v_bench: dict) -> None:
        if vname == "__base__":
            for s in args.seeds:
                out_p = out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{s}.json"
                def _upd_base(cur: dict, _s=s, _vb=v_bench) -> dict:
                    base_rep = cur if cur else dict(reports[_s])
                    dst = base_rep.setdefault("base_eval", {})
                    for b, bval in _vb.items():
                        dst.setdefault(b, bval)
                    return base_rep
                reports[s] = atomic_update_json(out_p, _upd_base)
        else:
            s, key = seed_by_vname[vname]
            out_p = out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{s}.json"
            def _upd_var(cur: dict, _s=s, _k=key, _vb=v_bench) -> dict:
                base_rep = cur if cur else dict(reports[_s])
                dst = base_rep.setdefault(_k, {})
                for b, bval in _vb.items():
                    dst.setdefault(b, bval)
                return base_rep
            reports[s] = atomic_update_json(out_p, _upd_var)

    groups = list(pending_by_suites.items())
    for gi, (suite_tuple, group_variants) in enumerate(groups):
        sharded_variants = slice_variant_shard(group_variants, args.variant_shard)
        if not sharded_variants:
            continue
        eff_max_len = args.max_model_len
        if args.eval_max_new_tokens is not None:
            eff_max_len = max(eff_max_len or 0, int(args.eval_max_new_tokens) + 1536)
        n_loras = sum(1 for _, ads, _ in sharded_variants if ads)
        evaluate_variants_single_vllm_session(
            base_model=args.m2_base,
            revision=args.m2_revision,
            variants=sharded_variants,
            suites=list(suite_tuple),
            prompt_mode=args.prompt_mode,
            seed=args.seeds[0],
            max_model_len=eff_max_len,
            max_new_tokens_override=args.eval_max_new_tokens,
            max_lora_rank=max(8, DEFAULT_CONFIG.rank),
            max_loras=max(1, min(8, n_loras)),
            gpu_memory_utilization=args.gpu_mem_util,
            on_variant_done=_on_done,
            release_gpu_when_generated=(gi == len(groups) - 1),
        )


if __name__ == "__main__":
    main()
