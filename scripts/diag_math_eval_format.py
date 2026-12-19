#!/usr/bin/env python3
"""Diagnostic: is a model's low MATH-500 score real, or an evaluation-format artifact?

For each model and each (prompt_mode, max_new_tokens) setting, samples MATH-500 with the harness benchmark spec
as-is (same prompts, temperature, top_p and stop strings), overriding only n_samples and max_new_tokens, and reports accuracy, the fraction of outputs cut at the
token limit, the fraction containing a \\boxed{} answer, and a few raw output heads/tails.

Diagnostic only: it does not write any headline result.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_harness.benchmarks import load_benchmark  # noqa: E402
from src.eval_harness.model_loader import AdapterSpec, MergedModelContext  # noqa: E402
from src.eval_harness.runner import atomic_write_json, score_math_generations  # noqa: E402
from src.eval_harness.verifiers import extract_boxed  # noqa: E402


def parse_model(spec: str) -> dict:
    """NAME=REPO[@REVISION][+ADAPTER_PT]"""
    name, rest = spec.split("=", 1)
    adapter = None
    if "+" in rest:
        rest, adapter = rest.split("+", 1)
    repo, rev = (rest.split("@", 1) + [None])[:2]
    return {"name": name, "repo": repo, "revision": rev, "adapter": adapter}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", required=True, type=parse_model, dest="models")
    ap.add_argument("--settings", nargs="+", default=["base:768", "base:4096", "instruct:4096"],
                    help="PROMPT_MODE:MAX_NEW_TOKENS")
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--output", default="results/evals/diag_math_eval_format.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    out_path = REPO_ROOT / args.output
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    for m in args.models:
        adapters = [AdapterSpec.parse(m["adapter"])] if m["adapter"] else []
        with MergedModelContext(m["repo"], adapters, revision=m["revision"]) as path:
            rev = None if adapters else m["revision"]
            tok = AutoTokenizer.from_pretrained(path, revision=rev, trust_remote_code=True)
            llm = LLM(model=path, revision=rev, tokenizer=path, tokenizer_revision=rev, dtype="bfloat16",
                      max_model_len=6144, gpu_memory_utilization=args.gpu_mem_util, seed=args.seed,
                      trust_remote_code=True, enable_prefix_caching=True)
            for setting in args.settings:
                pm, mnt = setting.split(":")
                key = f"{m['name']}|{setting}"
                if key in report:
                    continue
                if pm == "instruct" and not getattr(tok, "chat_template", None):
                    report[key] = {"skipped": "no chat template"}
                    atomic_write_json(out_path, report)
                    continue
                spec = load_benchmark("math500", prompt_mode=pm, tokenizer=tok,
                                      n_samples_override=args.n_samples, max_new_tokens_override=int(mnt))
                sp = SamplingParams(n=spec.n_samples, temperature=spec.temperature, top_p=spec.top_p, max_tokens=spec.max_new_tokens,
                                    stop=spec.stop or None, seed=args.seed)
                t0 = time.time()
                outs = llm.generate([it["prompt"] for it in spec.items], sp, use_tqdm=False)
                gens = [[o.text for o in r.outputs] for r in outs]
                flat = [o for r in outs for o in r.outputs]
                scored = score_math_generations(spec, gens)
                report[key] = {
                    "model": m, "prompt_mode": pm, "max_new_tokens": int(mnt), "n_samples": spec.n_samples,
                    "accuracy_avg_at_k": scored["avg_at_k"],
                    "truncated_frac": round(sum(o.finish_reason == "length" for o in flat) / len(flat), 4),
                    "boxed_frac": round(sum(extract_boxed(o.text) is not None for o in flat) / len(flat), 4),
                    "mean_out_tokens": round(sum(len(o.token_ids) for o in flat) / len(flat), 1),
                    "examples": [{"head": o.text[:300], "tail": o.text[-300:], "finish": o.finish_reason}
                                 for o in flat[:3]],
                    "wall_sec": round(time.time() - t0, 1),
                }
                r = report[key]
                print(f"[diag] {key}: acc={r['accuracy_avg_at_k']:.4f} truncated={r['truncated_frac']:.3f} "
                      f"boxed={r['boxed_frac']:.3f} mean_tokens={r['mean_out_tokens']}", flush=True)
                atomic_write_json(out_path, report)
            ec = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
            if ec is not None and hasattr(ec, "shutdown"):
                try:
                    ec.shutdown()
                except Exception:
                    pass
            del llm
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
