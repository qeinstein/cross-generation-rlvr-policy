#!/usr/bin/env python3
"""Re-score archived code generations (no GPU) into Step-5-style per-seed result JSONs.

Used after the sandbox BLAS-thread fix: on a 256-core host every HumanEval+/MBPP+ test program (their checkers
import numpy) hung until the wall timeout, so those suites scored 0. The raw generations were archived by the
evaluator ($RLVR_GENERATIONS_DIR/<model>__<prompt_mode>__<variant>__<suite>.json.gz); this script re-runs only
the verification with the identical harness scorer and timeouts, and replaces the scoring fields of
`base_eval` / `eval` / `alltok_raw_eval`, keeping the generation-side fields (gen time, mean tokens).

  python scripts/rescore_code_from_generations.py \
      --generations-dir results/generations/13d_code_base \
      --json-prefix results/evals/step13_code_base_1.7b_code_base --seeds 42 123 456
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.eval_harness.benchmarks import load_benchmark  # noqa: E402
from src.eval_harness.runner import (  # noqa: E402
    atomic_write_json,
    score_code_exec_generations,
    score_code_stdio_generations,
)

GEN_FIELDS = ("megabatch_gen_sec", "mean_gen_tokens")
REASON = "sandbox BLAS-thread fix: HE+/MBPP+ checkers import numpy, which hung under RLIMIT_AS on a 256-core host"


def find_archive(gen_dir: Path, variant: str, suite: str) -> Path | None:
    hits = sorted(gen_dir.glob(f"*__{variant}__{suite}.json.gz"))
    if len(hits) > 1:
        raise RuntimeError(f"ambiguous archives for {variant}/{suite}: {hits}")
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations-dir", required=True)
    ap.add_argument("--json-prefix", required=True, help="per-seed JSON path without the _s<seed>.json suffix")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--suites", nargs="+", default=["humaneval_plus", "mbpp_plus", "livecodebench"])
    ap.add_argument("--code-timeout-sec", type=float, default=3.0)
    ap.add_argument("--code-mem-limit-mb", type=int, default=1024)
    args = ap.parse_args()

    gen_dir = Path(args.generations_dir)
    paths = {s: Path(f"{args.json_prefix}_s{s}.json") for s in args.seeds}
    reports = {s: json.loads(p.read_text(encoding="utf-8")) for s, p in paths.items()}
    meta = reports[args.seeds[0]]["meta"]
    prompt_mode = meta.get("prompt_mode") or "base"
    from transformers import AutoTokenizer

    tok_kw = {"trust_remote_code": True}
    if meta.get("m2_revision"):
        tok_kw["revision"] = meta["m2_revision"]
    tok = AutoTokenizer.from_pretrained(meta["m2_base"], **tok_kw)

    # variant name in the archive -> list of (seed, report key)
    targets: dict[str, list[tuple[int, str]]] = {"__base__": [(s, "base_eval") for s in args.seeds]}
    for s in args.seeds:
        targets[f"s{s}_default"] = [(s, "eval")]
        targets[f"s{s}_alltok_raw"] = [(s, "alltok_raw_eval")]

    for suite in args.suites:
        spec = load_benchmark(suite, prompt_mode=prompt_mode, tokenizer=tok)
        scorer = score_code_exec_generations if spec.kind == "code_exec" else score_code_stdio_generations
        for variant, dests in targets.items():
            arc = find_archive(gen_dir, variant, suite)
            if arc is None:
                print(f"[rescore] no archive for {variant}/{suite}; skipped", flush=True)
                continue
            with gzip.open(arc, "rt", encoding="utf-8") as f:
                payload = json.load(f)
            ids = [it["id"] for it in spec.items]
            if payload["problem_ids"] != ids or payload["n_samples"] != spec.n_samples:
                raise RuntimeError(f"{arc}: archived problems/samples do not match the current {suite} spec")
            t0 = time.perf_counter()
            res = scorer(spec, payload["generations"], timeout_sec=args.code_timeout_sec,
                         mem_limit_mb=args.code_mem_limit_mb, assert_no_think=prompt_mode == "instruct",
                         progress_label=f"rescore {variant}|{suite}")
            res["verify_sec"] = round(time.perf_counter() - t0, 2)
            res["rescored"] = {"reason": REASON, "archive": arc.name,
                               "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            for s, key in dests:
                old = reports[s].get(key, {}).get(suite, {})
                if old:
                    res_s = {**res, **{k: old[k] for k in GEN_FIELDS if k in old}}
                    res_s["rescored"] = {**res["rescored"], "previous_pass_at_1": old.get("pass_at_1")}
                else:
                    res_s = res
                reports[s].setdefault(key, {})[suite] = res_s
                atomic_write_json(paths[s], reports[s])
            print(f"[rescore] {variant}|{suite}: pass@1={res['pass_at_1'] * 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
