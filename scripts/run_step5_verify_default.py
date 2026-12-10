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

from src.compiler.default_recipe import DEFAULT_CONFIG, compile_fork_default_multiseed
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session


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
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--cache-batch-size", type=int, default=24)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--adapter-dir", default="results/adapters/default_v1")
    parser.add_argument("--reuse-r1-cache-dir", default="", help="Optional dir containing cache_{scale}_s{seed}.pt")
    parser.add_argument("--out-dir", default="results/evals")
    parser.add_argument("--ledger", default="results/compute_ledger.jsonl")
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[int, dict] = {}
    adapter_paths: dict[int, Path] = {}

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

    # Stage 2: Single persistent vLLM session evaluating Base + all compiled seeds with zero missing cells
    pending_variants: list[tuple[str, list[AdapterSpec], int]] = []
    any_base = next(
        (
            reports[s]["base_eval"]
            for s in args.seeds
            if "base_eval" in reports[s] and all(b in reports[s]["base_eval"] for b in args.benchmarks)
        ),
        None,
    )
    if any_base is None:
        pending_variants.append(("__base__", [], args.seeds[0]))
    else:
        for s in args.seeds:
            reports[s]["base_eval"] = any_base
            atomic_write_json(out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{s}.json", reports[s])

    seed_by_vname: dict[str, int] = {}
    for s in args.seeds:
        if "eval" not in reports[s] or any(b not in reports[s]["eval"] for b in args.benchmarks):
            vname = f"s{s}_default"
            seed_by_vname[vname] = s
            pending_variants.append((vname, [AdapterSpec(path=str(adapter_paths[s]), scale=DEFAULT_CONFIG.alpha)], s))

    if not pending_variants:
        print(f"[Step5 {args.scale}] All evaluations already complete!", flush=True)
        return

    def _on_done(vname: str, v_bench: dict) -> None:
        if vname == "__base__":
            for s in args.seeds:
                reports[s].setdefault("base_eval", {}).update(v_bench)
                atomic_write_json(out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{s}.json", reports[s])
        else:
            s = seed_by_vname[vname]
            reports[s].setdefault("eval", {}).update(v_bench)
            atomic_write_json(out_dir / f"{args.out_prefix}_{args.scale.lower()}_s{s}.json", reports[s])

    # Compute strictly missing suites so partial-suite resume never re-evaluates completed suites
    missing_suites: list[str] = []
    for b in args.benchmarks:
        base_missing = any(b not in reports[s].get("base_eval", {}) for s in args.seeds)
        eval_missing = any(b not in reports[s].get("eval", {}) for s in args.seeds)
        if base_missing or eval_missing:
            missing_suites.append(b)
    if not missing_suites:
        print(f"[Step5 {args.scale}] All evaluations already complete!", flush=True)
        return

    evaluate_variants_single_vllm_session(
        base_model=args.m2_base,
        revision=args.m2_revision,
        variants=pending_variants,
        suites=missing_suites,
        prompt_mode=args.prompt_mode,
        seed=args.seeds[0],
        max_model_len=args.max_model_len,
        max_lora_rank=max(8, DEFAULT_CONFIG.rank),
        max_loras=max(1, min(8, len(seed_by_vname))),
        gpu_memory_utilization=args.gpu_mem_util,
        on_variant_done=_on_done,
        release_gpu_when_generated=True,
    )


if __name__ == "__main__":
    main()
