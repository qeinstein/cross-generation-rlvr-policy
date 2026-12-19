#!/usr/bin/env python3
"""Unified CLI for full-benchmark vLLM evaluation (Step 1 of plan.md).

Examples:
  # Full core math + hard math on Qwen3-8B-Base
  python3 scripts/run_eval.py \
    --model Qwen/Qwen3-8B-Base \
    --suites core_math hard_math \
    --seed 42 \
    --output results/evals/qwen3_8b_base_s42.json

  # Merged multi-domain composition (Math + Code Rank-1 adapters)
  python3 scripts/run_eval.py \
    --model Qwen/Qwen3-8B-Base \
    --adapters adapters/math_r1.pt:1.0 adapters/code_r1.pt:1.0 \
    --suites math500 amc23 humaneval_plus mbpp_plus mmlu_nonmath \
    --seed 42 \
    --output results/evals/qwen3_8b_composed_s42.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python3 scripts/run_eval.py` without editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_harness.benchmarks import SUITE_PRESETS
from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import run_evaluation_job


def expand_suites(raw_suites: list[str]) -> list[str]:
    expanded: list[str] = []
    for s in raw_suites:
        if s in SUITE_PRESETS:
            expanded.extend(SUITE_PRESETS[s])
        else:
            expanded.append(s)
    # Deduplicate preserving order
    return list(dict.fromkeys(expanded))


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified full-benchmark vLLM evaluation CLI")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint directory")
    parser.add_argument(
        "--adapters",
        nargs="*",
        default=[],
        help="Optional Rank-k .pt adapter(s) as PATH or PATH:SCALE (e.g. math.pt:1.0 code.pt:1.0)",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        required=True,
        help="Benchmark names or presets (core_math, hard_math, code, forgetting, all_math)",
    )
    parser.add_argument("--prompt-mode", choices=["base", "instruct"], default="base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tp", type=int, default=1, help="vLLM tensor_parallel_size")
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None, help="Override k across all suites")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output", required=True, help="Output JSON path (atomic incremental saves)")
    args = parser.parse_args()

    suites = expand_suites(args.suites)
    adapters = [AdapterSpec.parse(a) for a in args.adapters]

    run_evaluation_job(
        model=args.model,
        suites=suites,
        output_path=args.output,
        adapters=adapters,
        prompt_mode=args.prompt_mode,
        seed=args.seed,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        n_samples_override=args.n_samples,
        max_new_tokens_override=args.max_new_tokens,
        resume=not args.no_resume,
        release_gpu_when_generated=True,
    )


if __name__ == "__main__":
    main()
