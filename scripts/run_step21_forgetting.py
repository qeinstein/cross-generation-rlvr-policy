#!/usr/bin/env python3
"""Step 21 — Non-domain forgetting audit (MMLU-500 non-math + ARC-Challenge).

Evaluates the untouched base model and every seed's compiled ForkCompile-Default adapter in ONE
persistent vLLM session (multi-LoRA batching, shared prefix cache), saving per-problem arrays for
the Step 22 paired statistics. Composed multi-domain adapters are covered inside Step 17, whose
suites include `mmlu_500` and `arc_challenge`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_harness.model_loader import AdapterSpec
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 21 non-domain forgetting audit")
    parser.add_argument("--base", required=True, help="Target base model (M2_base) the adapters were compiled onto")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--adapters", nargs="+", required=True, help="SEED=PATH entries, e.g. 42=results/.../s42.pt")
    parser.add_argument(
        "--alltok-adapters",
        nargs="*",
        default=[],
        help="Optional AllTok-raw SEED=PATH entries evaluated in the same vLLM session (saved to alltok_raw_eval)",
    )
    parser.add_argument("--suites", nargs="+", default=["mmlu_500", "arc_challenge"])
    parser.add_argument("--prompt-mode", default="base", choices=["base", "instruct", "math_4shot"])
    parser.add_argument("--gpu-mem-util", type=float, default=0.92)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from src.eval_harness.benchmarks import canonical_suite_name
    args.suites = [canonical_suite_name(s) for s in args.suites]

    seed_paths: list[tuple[int, str]] = []
    for raw in args.adapters:
        seed_s, path = raw.split("=", 1)
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing compiled adapter for seed {seed_s}: {path}")
        seed_paths.append((int(seed_s), path))

    alltok_paths: list[tuple[int, str]] = []
    for raw in args.alltok_adapters:
        seed_s, path = raw.split("=", 1)
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing AllTok-raw adapter for seed {seed_s}: {path}")
        alltok_paths.append((int(seed_s), path))

    report: dict = {
        "meta": {
            "experiment": "step21_forgetting",
            "base": args.base,
            "revision": args.revision,
            "scale": args.scale,
            "suites": list(args.suites),
            "adapters": {str(s): p for s, p in seed_paths},
            "alltok_adapters": {str(s): p for s, p in alltok_paths},
        },
        "base_eval": {},
        "eval": {},
        "alltok_raw_eval": {},
    }
    out_path = Path(args.output)

    variants = [("__base__", [], seed_paths[0][0])]
    variants += [(f"fork_s{s}", [AdapterSpec(path=p, scale=1.0)], s) for s, p in seed_paths]
    variants += [(f"alltok_s{s}", [AdapterSpec(path=p, scale=1.0)], s) for s, p in alltok_paths]

    def _on_done(vname: str, v_bench: dict) -> None:
        if vname == "__base__":
            report["base_eval"].update(v_bench)
        elif vname.startswith("alltok_"):
            report["alltok_raw_eval"].setdefault(vname, {}).update(v_bench)
        else:
            report["eval"].setdefault(vname, {}).update(v_bench)
        atomic_write_json(out_path, report)

    evaluate_variants_single_vllm_session(
        base_model=args.base,
        revision=args.revision,
        variants=variants,
        suites=args.suites,
        prompt_mode=args.prompt_mode,
        seed=seed_paths[0][0],
        max_lora_rank=8,
        max_loras=max(8, len(variants) - 1),
        gpu_memory_utilization=args.gpu_mem_util,
        on_variant_done=_on_done,
        release_gpu_when_generated=True,
    )
    report["complete"] = True
    atomic_write_json(out_path, report)


if __name__ == "__main__":
    main()
