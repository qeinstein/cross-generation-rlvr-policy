#!/usr/bin/env python3
"""Score a base model and its adapters under protocol v2, all in one vLLM session.

Writes the same generation files as scripts/step1_teacher_eval_audit.py, so its `score` command grades them.

  python scripts/eval_v2.py --model student_1.7b --suite dev --settings simplerl:0.7 simplerl:1.0 \\
      --arms base port_s42=results/adapters_v2/7b_1.7b/port_s42.pt

Adapters run as LoRA modules, not merged into the bf16 weights: merging would round away part of a rank-1 update.
`--check` compares vLLM's log-probs for the first adapter with the training code's.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

import step1_teacher_eval_audit as audit  # noqa: E402

SUITES = {"dev": None, "confirm": None, "gsm8k": "gsm8k", "amc23": "amc23", "aime": "aime_24_26",
          "olympiad": "olympiadbench"}


# Samples per problem. On held-out problems each adapter is one of three seeds, so 2 each gives 6 per problem.
SAMPLES = {"dev": 4, "confirm": 8, "gsm8k": 1, "amc23": 16, "aime": 8, "olympiad": 2}


def n_samples(suite: str, adapter: bool) -> int:
    return 2 if suite == "dev" and adapter else SAMPLES[suite]


def load_suite(suite: str) -> list[dict]:
    if SUITES[suite] is None:
        return audit.load_problems(suite, 300, 42)
    from src.eval_harness.benchmarks import format_math_prompt, load_benchmark

    pre, post = format_math_prompt("\0").split("\0")
    items = []
    for it in load_benchmark(SUITES[suite]).items:
        assert it["prompt"].startswith(pre) and it["prompt"].endswith(post)
        gold = it["gold"]
        items.append({"id": it["id"], "problem": it["prompt"][len(pre):len(it["prompt"]) - len(post)],
                      "gold": gold, "level": it.get("level", 0)})
    return items


def check_adapter(llm, req, repo: str, pt: str, prompts: list[str]) -> None:
    """Greedy tokens and their log-probs from vLLM, against a plain forward pass with the training-time adapter."""
    import torch
    from vllm import SamplingParams

    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=64, logprobs=0), lora_request=req)
    base = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=64, logprobs=0))
    from src.compiler.offline_compiler import load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters

    m = load_text_causal_lm(repo, device="cpu", dtype=torch.bfloat16, attn_implementation="sdpa")
    ads = attach_rank_adapters(m, rank=next(iter(torch.load(pt, weights_only=True).values()))["lora_A"].shape[0])
    load_rank_adapters(ads, pt)
    gaps, gaps_off = [], []  # vLLM against the training code with the adapter, and with it switched off
    for o in outs:
        p, g = list(o.prompt_token_ids), list(o.outputs[0].token_ids)
        for scale, into in ((1.0, gaps), (0.0, gaps_off)):
            for ad in ads.values():
                ad.scale = scale
            with torch.inference_mode():
                lp = torch.log_softmax(m(torch.tensor([p + g])).logits[0, len(p) - 1:-1].float(), -1)
            into += [abs(float(a) - d[t].logprob) for a, d, t in zip(lp[range(len(g)), g], o.outputs[0].logprobs, g)]
    changed = sum(a.outputs[0].token_ids != b.outputs[0].token_ids for a, b in zip(outs, base))
    gap, off = sum(gaps) / len(gaps), sum(gaps_off) / len(gaps)
    print(f"[eval] adapter check: mean |log-prob gap| {gap:.4f} (adapter off: {off:.4f}), max {max(gaps):.4f} over "
          f"{len(gaps)} tokens; adapter changed {changed}/{len(prompts)} greedy answers", flush=True)
    if gap > 0.05 or gap > 0.5 * off:
        sys.exit("vLLM and the training code disagree about the adapter")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=audit.MODELS, required=True)
    ap.add_argument("--suite", choices=SUITES, nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", required=True, metavar="PROMPT:TEMP")
    ap.add_argument("--arms", nargs="+", default=["base"], metavar="NAME=PATH", help="'base' = no adapter")
    ap.add_argument("--n", type=int, default=None, help="samples per problem; default: SAMPLES, by suite")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=None, help="leave unset on a dedicated GPU")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    arms = [(a.split("=", 1) + [None])[:2] if "=" in a else [a, None] for a in args.arms]
    settings = [(s.split(":")[0], float(s.split(":")[1])) for s in args.settings]
    jobs = []
    for suite in args.suite:
        for arm, pt in arms:
            name = args.model if pt is None else f"{args.model}+{arm}"
            n = args.n or n_samples(suite, pt is not None)
            for style, temp in settings:
                out = audit.OUT_DIR / "generations" / (
                    f"{name}__{suite}__{style}__T{temp}__s{args.seed}{audit.n_tag(n, temp)}.json.gz")
                if not audit.already_done(out, repo=audit.MODELS[args.model], max_tokens=args.max_tokens,
                                          n=n if temp > 0 else 1,
                                          **({"adapter_sha": audit.file_hash(pt)} if pt else {})):
                    jobs.append((suite, name, arm, pt, style, temp, n, out))
    if not jobs:
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from src.eval_harness.model_loader import AdapterSpec, export_adapters_as_peft_dir

    tmp = Path(tempfile.mkdtemp(prefix="lora_"))
    loras, rank = {}, 1
    for i, (arm, pt) in enumerate((a, p) for a, p in arms if p is not None):
        d, r = export_adapters_as_peft_dir([AdapterSpec(path=pt)], tmp / arm)
        loras[arm], rank = LoRARequest(arm, i + 1, d), max(rank, r)
    kw = {}
    if loras:
        kw = {"enable_lora": True, "max_loras": min(len(loras), 16), "max_cpu_loras": len(loras) + 1,
              "max_lora_rank": next(r for r in (1, 8, 16, 32, 64) if r >= rank)}
    llm = LLM(model=audit.MODELS[args.model], dtype="bfloat16", max_model_len=args.max_tokens + 2048, seed=args.seed,
              enable_prefix_caching=True, **audit.engine_memory(args.model, args.gpu_mem_util), **kw)
    tok = llm.get_tokenizer()
    items = {s: load_suite(s) for s in args.suite}
    if args.check and loras:
        arm, pt = next((a, p) for a, p in arms if p is not None)
        check_adapter(llm, loras[arm], audit.MODELS[args.model], pt,
                      [audit.build_prompt(it["problem"], "simplerl") for it in items[args.suite[0]][:4]])

    prompts, params, reqs, spans = [], [], [], []
    for suite, name, arm, pt, style, temp, n, out in jobs:
        chat = style == "simplerl"
        sp = SamplingParams(n=n if temp > 0 else 1, temperature=temp, top_p=0.95, max_tokens=args.max_tokens,
                            seed=audit.sampling_seed(args.seed, arm), stop=None if chat else audit.HARNESS_STOPS,
                            stop_token_ids=audit.CHATML_STOP_IDS if chat else None)
        spans.append((len(prompts), len(prompts) + len(items[suite])))
        prompts += [audit.build_prompt(it["problem"], style) for it in items[suite]]
        params += [sp] * len(items[suite])
        reqs += [loras.get(arm)] * len(items[suite])
    t0 = time.time()
    outs = llm.generate(prompts, params, lora_request=reqs if loras else None)
    wall = round(time.time() - t0, 1)
    for (suite, name, arm, pt, style, temp, n, out), (a, b) in zip(jobs, spans):
        rows = [{**it, "samples": [audit.sample_record(o, tok) for o in req.outputs]}
                for it, req in zip(items[suite], outs[a:b])]
        audit.write_generations(out, {
            "model": name, "repo": audit.MODELS[args.model], "adapter": pt,
            "adapter_sha": audit.file_hash(pt) if pt else None, "n": n if temp > 0 else 1, "stage": suite, "prompt": style,
            "temperature": temp, "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed,
            "example_prompt": prompts[a], "wall_sec": wall, "wall_sec_shared_by": len(jobs), "rows": rows})
        print(f"[eval] wrote {out.name}", flush=True)
    print(f"[eval] {len(prompts)} prompts in {wall}s", flush=True)


if __name__ == "__main__":
    main()
