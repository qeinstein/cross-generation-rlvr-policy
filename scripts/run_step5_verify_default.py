"""Step 5 verification runner for the locked zero-tuning ForkCompile-Default algorithm.

Compiles a single pure Rank-1 (r=1, alpha=1.0) adapter using `compile_fork_default`
(automatic 1R vs 2R Proximal Moving Anchor from Step-0 median(|Delta_RL|_fork) < 0.25)
and evaluates Base + ForkCompile-Default on full MATH-500 (N=500, k=8), Hard L4-5 Pass@32
(N=262, k=32), and AMC23 (N=40, k=64) with zero missing cells.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compiler.default_recipe import DEFAULT_CONFIG, compile_fork_default
from src.eval_harness.benchmarks import load_benchmark
from src.eval_harness.model_loader import export_adapters_as_peft_dir
from src.eval_harness.runner import VLLMEvaluator, atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ForkCompile-Default with zero missing cells (Step 5).")
    parser.add_argument("--m1-base", required=True)
    parser.add_argument("--m1-rl", required=True)
    parser.add_argument("--m2-base", required=True)
    parser.add_argument("--scale", required=True, help="e.g. 0.6B, 1.7B, 4B")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "math500_hard_p32", "amc23"])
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

    # Stage 1: Compile ForkCompile-Default for every missing seed
    for seed in args.seeds:
        out_path = out_dir / f"step5_default_{args.scale.lower()}_s{seed}.json"
        if out_path.exists():
            rep = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            rep = {
                "meta": {
                    "scale": args.scale,
                    "seed": seed,
                    "m1_base": args.m1_base,
                    "m1_rl": args.m1_rl,
                    "m2_base": args.m2_base,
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

            comp = compile_fork_default(
                m1_base=args.m1_base,
                m1_rl=args.m1_rl,
                m2_base=args.m2_base,
                save_path=ad_path,
                scale=args.scale,
                seed=seed,
                config=DEFAULT_CONFIG,
                cache_r1_path=cache_r1,
                cache_r2_path=cache_r2,
                micro_batch_size=args.micro_batch_size,
                cache_batch_size=args.cache_batch_size,
                grad_checkpointing=args.grad_checkpointing,
                ledger_path=args.ledger,
            )
            rep["compile"] = comp
            atomic_write_json(out_path, rep)
            print(
                f"[Step5 {args.scale} s{seed}] rounds={comp['rounds_executed']} "
                f"(med_d_rl={comp['shift_diagnostics']['median_abs_delta_rl_forks']:.4f}, "
                f"auto_r2={comp['auto_triggered_round2']}) | "
                f"e2e={comp['compute']['e2e_offline_compile_sec']:.1f}s",
                flush=True,
            )

    # Stage 2: Single vLLM session evaluating Base + all compiled seeds with zero missing cells
    specs = [load_benchmark(b, prompt_mode="base") for b in args.benchmarks]
    need_base = any("base_eval" not in reports[s] or any(b not in reports[s]["base_eval"] for b in args.benchmarks) for s in args.seeds)
    need_seeds = [
        s for s in args.seeds
        if "eval" not in reports[s] or any(b not in reports[s]["eval"] for b in args.benchmarks)
    ]

    if not need_base and not need_seeds:
        print(f"[Step5 {args.scale}] All evaluations already complete!", flush=True)
        return

    peft_dirs: dict[int, Path] = {}
    try:
        for s in need_seeds:
            peft_dirs[s] = export_adapters_as_peft_dir([adapter_paths[s]], scales=[DEFAULT_CONFIG.alpha])

        evaluator = VLLMEvaluator(
            args.m2_base,
            enable_lora=bool(need_seeds),
            max_loras=max(1, min(8, len(need_seeds))),
            max_lora_rank=max(8, DEFAULT_CONFIG.rank),
            max_model_len=2048,
            gpu_memory_utilization=args.gpu_mem_util,
            seed=args.seeds[0],
        )
        try:
            if need_base:
                base_res = evaluator.evaluate_benchmarks(specs, lora_request=None)
                for s in args.seeds:
                    reports[s]["base_eval"] = base_res
                    atomic_write_json(out_dir / f"step5_default_{args.scale.lower()}_s{s}.json", reports[s])
                for b, m in base_res.items():
                    print(f"[{args.scale} Base | {b}] avg@k={m['avg_at_k']:.4f} Pass@k={m['pass_at_k']:.4f}", flush=True)

            if need_seeds:
                lora_items = [(f"s{s}_default", peft_dirs[s]) for s in need_seeds]
                all_res = evaluator.evaluate_multi_lora_batched(specs, lora_items, max_loras=min(8, len(lora_items)))
                for s in need_seeds:
                    res = all_res[f"s{s}_default"]
                    reports[s]["eval"] = res
                    atomic_write_json(out_dir / f"step5_default_{args.scale.lower()}_s{s}.json", reports[s])
                    for b, m in res.items():
                        print(
                            f"[{args.scale} ForkCompile-Default s{s} | {b}] "
                            f"avg@k={m['avg_at_k']:.4f} Pass@k={m['pass_at_k']:.4f}",
                            flush=True,
                        )
        finally:
            evaluator.close()
    finally:
        for d in peft_dirs.values():
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
