#!/usr/bin/env python3
"""Step 13 (code): re-measure the code Step-0 cold-start audit (gamma_CSH) under the current harness.

The legacy code audit (results/evals/phase6_step0_code_rlvr.json; HumanEval+ first 120 only) was
produced by a since-pruned script with the old sandbox, whose unbounded test concurrency could make
correct-but-slow programs hit the wall-clock timeout. This script re-measures it on the full Step 13
code suites with the fixed sandbox, using the exact same gamma_CSH definition as the math audits
(`compute_cold_start_audit`, symmetric prompt mode: M1-RL is scored with the same prompt format as
the M2 target it is paired with).

M2 per-problem outcomes are read from the Step 13 JSON (`base_eval`, identical across seeds); M1-RL is
evaluated here once per distinct prompt mode, with the same suites, sample counts and seed.

    python scripts/run_step13_code_step0.py \
        --m1-rl TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule \
        --pair code_base=results/evals/step13_code_base_1.7b_code_base_s42.json:base \
        --pair code_inst=results/evals/step13_code_inst_1.7b_code_inst_s42.json:instruct
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compiler.step0_audit import FROZEN_GAMMA_CSH_THRESHOLD, compute_cold_start_audit  # noqa: E402
from src.eval_harness.runner import atomic_write_json, evaluate_variants_single_vllm_session  # noqa: E402

CODE_SUITES = ["humaneval_plus", "mbpp_plus", "livecodebench"]


def parse_pair(spec: str) -> tuple[str, Path, str]:
    try:
        name, rest = spec.split("=", 1)
        path, mode = rest.rsplit(":", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--pair must be NAME=STEP13_JSON:PROMPT_MODE, got {spec!r}") from exc
    if mode not in ("base", "instruct"):
        raise argparse.ArgumentTypeError(f"prompt mode must be base|instruct, got {mode!r}")
    return name, Path(path), mode


def audit_pair(m2_eval: dict, m1_eval: dict, suites: list[str]) -> dict:
    out: dict = {}
    for s in suites:
        a, b = m2_eval[s], m1_eval[s]
        if int(a["n_samples"]) != int(b["n_samples"]):
            raise ValueError(f"{s}: n_samples mismatch M2={a['n_samples']} M1-RL={b['n_samples']}")
        if a.get("problem_ids") and b.get("problem_ids") and a["problem_ids"] != b["problem_ids"]:
            raise ValueError(f"{s}: problem order differs between M2 and M1-RL evaluations")
        csa = compute_cold_start_audit(a["per_problem_correct"], b["per_problem_correct"], n_samples=int(a["n_samples"]))
        out[s] = csa["math500_full"]  # key name is historical; this is the full suite
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m1-rl", required=True)
    ap.add_argument("--m1-revision", default=None)
    ap.add_argument("--pair", action="append", type=parse_pair, required=True, dest="pairs")
    ap.add_argument("--suites", nargs="+", default=CODE_SUITES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-model-len", type=int, default=3072)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--output", default="results/evals/step13_code_step0_audit.json")
    args = ap.parse_args()

    out_path = REPO_ROOT / args.output
    report: dict = json.loads(out_path.read_text()) if out_path.exists() else {}
    report.update({
        "step": "13_code_step0",
        "m1_rl": args.m1_rl,
        "seed": args.seed,
        "suites": args.suites,
        "frozen_gamma_csh_threshold": FROZEN_GAMMA_CSH_THRESHOLD,
        "supersedes": "results/evals/phase6_step0_code_rlvr.json (legacy script + legacy sandbox, HE+ first 120)",
    })
    report.setdefault("m1_rl_eval", {})
    report.setdefault("pairs", {})

    t0 = time.time()
    todo = []
    for mode in sorted({m for _, _, m in args.pairs}):
        missing = [s for s in args.suites if s not in report["m1_rl_eval"].get(mode, {})]
        if missing:
            todo.append((mode, missing))
    for idx, (mode, missing) in enumerate(todo):

        def _on_done(vname: str, v_bench: dict, _mode: str = mode) -> None:
            report["m1_rl_eval"].setdefault(_mode, {}).update(v_bench)
            atomic_write_json(out_path, report)

        evaluate_variants_single_vllm_session(
            base_model=args.m1_rl,
            revision=args.m1_revision,
            variants=[("__base__", [], args.seed)],
            suites=missing,
            prompt_mode=mode,
            seed=args.seed,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_mem_util,
            on_variant_done=_on_done,
            release_gpu_when_generated=idx == len(todo) - 1,
        )

    for name, path, mode in args.pairs:
        m2_report = json.loads((REPO_ROOT / path).read_text())
        m2_eval = m2_report["base_eval"]
        res = audit_pair(m2_eval, report["m1_rl_eval"][mode], args.suites)
        report["pairs"][name] = {"m2_json": str(path), "prompt_mode": mode, "cold_start_audit": res}
        for s, r in res.items():
            print(f"[Step13 code Step-0] {name} {s}: gamma_CSH={r['cold_start_hard_frac']*100:.2f}% "
                  f"(M1-RL avg@k={r['m1_avg_at_k']:.4f}, M2 avg@k={r['m2_avg_at_k']:.4f}, n={r['n_problems']})",
                  flush=True)
    report["wall_sec"] = round(report.get("wall_sec", 0.0) + time.time() - t0, 1)
    report["complete"] = True
    atomic_write_json(out_path, report)


if __name__ == "__main__":
    main()
