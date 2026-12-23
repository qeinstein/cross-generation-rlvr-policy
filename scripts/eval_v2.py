#!/usr/bin/env python3
"""Score a base model and its adapters under protocol v2, all in one vLLM session.

Writes the same generation files as scripts/step1_teacher_eval_audit.py, so its `score` command grades them.

  python scripts/eval_v2.py --model student_1.7b --suite dev --settings simplerl:0.7 simplerl:1.0 \\
      --arms base port_s42=results/adapters_v2/7b_1.7b/port_s42.pt

Adapters run as LoRA modules, not merged into the bf16 weights: merging would round away part of a rank-1 update.
`--check` compares vLLM's log-probs for every adapter with the training code's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

import step1_teacher_eval_audit as audit  # noqa: E402
from src.eval_harness import code_suites  # noqa: E402
from src.eval_harness.drafting import generate, generate_rounds, graph_limits, speculation  # noqa: E402

SUITES = {"dev": None, "confirm": None, "gsm8k": "gsm8k", "amc23": "amc23", "aime": "aime_24_26",
          "olympiad": "olympiadbench", **code_suites.SUITES}
DEV = ("dev", "code_dev")


# Samples per problem. On held-out problems each adapter is one of three seeds, so 2 each gives 6 per problem.
SAMPLES = {"dev": 4, "confirm": 8, "gsm8k": 1, "amc23": 16, "aime": 8, "olympiad": 2,
           "code_dev": 4, "humaneval": 64, "mbpp": 8, "lcb": 8}


def n_samples(suite: str, adapter: bool) -> int:
    return 2 if suite in DEV and adapter else SAMPLES[suite]


def load_suite(suite: str) -> list[dict]:
    if suite in code_suites.SUITES:
        return code_suites.load_suite(suite)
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


def check_adapters(llm, reqs: dict, repo: str, pts: dict, prompts: list[str], dtype: str = "bfloat16",
                   background: bool = False):
    """Greedy tokens and log-probs from vLLM for every adapter, against the training code's forward pass.

    background: compare in a process of its own while the engine goes on, and return it. Save nothing before its wait().

    The reference is float32 where it fits in memory: more exact than bf16, for a bf16 engine as for a float16 one.
    """
    from vllm import SamplingParams

    def answers(**kw) -> list[tuple]:
        """(prompt tokens, answer tokens, the engine's log-prob of each)"""
        return [(list(o.prompt_token_ids), list(o.outputs[0].token_ids),
                 [x[t].logprob for t, x in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)])
                for o in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=64, logprobs=0), **kw)]

    data = {a: answers(lora_request=r) for a, r in reqs.items()}, answers(), repo, {a: str(p) for a, p in pts.items()}, dtype
    if background:
        from src.eval_harness.background_check import BackgroundCheck

        return BackgroundCheck(judge_adapters, *data)
    judge_adapters(*data)


def judge_adapters(outs: dict, plain: list, repo: str, pts: dict, dtype: str) -> None:
    import torch

    from src.compiler.offline_compiler import load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters

    rank_of = {a: torch.load(p, weights_only=True).popitem()[1]["lora_A"].shape[0] for a, p in pts.items()}
    loaded = m = ads = None
    for arm, pt in sorted(pts.items(), key=lambda x: rank_of[x[0]]):
        if rank_of[arm] != loaded:
            m = ads = None  # free the old model first: two 14B copies do not fit in host memory
            m = audit.reference_model(repo, lambda r, d: load_text_causal_lm(r, device="cpu", dtype=d, attn_implementation="sdpa"),
                                      None if dtype == "bfloat16" else torch.float32)
            loaded = rank_of[arm]
            ads = attach_rank_adapters(m, rank=loaded)
        load_rank_adapters(ads, pt)
        gap, lps = {}, {}
        for scale in (1.0, 0.0):  # with the adapter, and with it switched off
            for ad in ads.values():
                ad.scale = scale
            d, lps[scale] = [], []
            for p, g, engine in outs[arm]:
                with torch.inference_mode():
                    lp = torch.log_softmax(m(torch.tensor([p + g])).logits[0, len(p) - 1:-1].float(), -1)
                lps[scale] += lp[range(len(g)), g].tolist()
                d += [abs(float(a) - x) for a, x in zip(lp[range(len(g)), g], engine)]
            gap[scale] = sum(d) / len(d)
        effect = sum(abs(a - b) for a, b in zip(lps[1.0], lps[0.0])) / len(lps[0.0])
        print(f"[eval] adapter check {arm}: mean |log-prob gap| {gap[1.0]:.4f}, with the adapter off {gap[0.0]:.4f}; "
              f"the adapter itself moves log-probs by {effect:.4f}"
              + ("" if effect > 0.05 else " (too little to tell whether vLLM applies it)"), flush=True)
        moved = 0.0  # does vLLM itself give other log-probs with the adapter, on the same tokens?
        for (_, g, engine), (_, g0, engine0) in zip(outs[arm], plain):
            for t, u, x, y in zip(g, g0, engine, engine0):
                if t != u:
                    moved = 1.0
                    break
                moved = max(moved, abs(x - y))
        if effect > 0.002 and moved == 0:
            sys.exit(f"vLLM ignores {arm}: identical log-probs with and without it")
        if not math.isfinite(gap[1.0]) or gap[1.0] > 0.08 or effect > 0.05 and gap[1.0] > 0.8 * gap[0.0]:
            sys.exit(f"vLLM and the training code disagree about {arm}")


def knowledge(llm, loras: dict, arms: dict, model: str) -> None:
    """Forgetting test: 500 non-maths MMLU questions and ARC-Challenge. The answer is the most likely letter."""
    from vllm import SamplingParams

    from src.eval_harness.benchmarks import load_benchmark

    items = [(b, it) for b in ("mmlu_500", "arc_challenge") for it in load_benchmark(b).items]
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    for arm, pt in arms.items():
        out = audit.OUT_DIR / "knowledge" / f"{model}{'' if pt is None else '+' + arm}.json"
        want = {"repo": audit.MODELS[model], "adapter_sha": audit.file_hash(pt) if pt else None}
        if out.exists():
            have = json.loads(out.read_text())
            if any(have[k] != v for k, v in want.items()):
                sys.exit(f"{out.name} was made with another adapter. Move it away or use another name.")
            continue
        right: dict[str, dict[str, int]] = {}
        for (bench, it), o in zip(items, llm.generate([it["prompt"] for _, it in items], sp, lora_request=loras.get(arm))):
            lp: dict[str, float] = {}
            for x in o.outputs[0].logprobs[0].values():
                k = (x.decoded_token or "").strip()
                lp[k] = max(lp.get(k, -1e9), x.logprob)
            pred = max(it["choice_letters"], key=lambda c: lp.get(c, -1e9))
            right.setdefault(bench, {})[it["id"]] = int(pred in lp and it["choice_letters"].index(pred) == it["gold_idx"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**want, "right": right}), encoding="utf-8")
        print(f"[eval] knowledge {out.stem}: " + ", ".join(
            f"{b} {100 * sum(v.values()) / len(v):.1f}" for b, v in right.items()), flush=True)


def family(arm: str) -> str:
    """port_s42, port_s123 and port_s456 are one arm built with three seeds."""
    return re.sub(r"_s\d+$", "", arm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=audit.MODELS, required=True)
    ap.add_argument("--suite", choices=SUITES, nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", required=True, metavar="PROMPT:TEMP")
    ap.add_argument("--then", choices=SUITES, nargs="+", default=[], metavar="SUITE",
                    help="after --suite dev or code_dev: run these at the prompt and temperature that scored best on dev, per arm")
    ap.add_argument("--arms", nargs="+", default=["base"], metavar="NAME=PATH", help="'base' = no adapter")
    ap.add_argument("--n", type=int, default=None, help="samples per problem; default: SAMPLES, by suite")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=None, help="leave unset on a dedicated GPU")
    ap.add_argument("--at", nargs="+", default=[], metavar="FAMILY=PROMPT:TEMP",
                    help="run this arm (all its seeds) at one setting of its own instead of --settings")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--knowledge", action="store_true", help="also run the forgetting tests (MMLU, ARC-Challenge)")
    ap.add_argument("--spec", type=int, default=None, metavar="K",
                    help="draft K tokens per step from finished answers (same distribution, faster). 0 = only while "
                         "the last answers finish. Default: off")
    ap.add_argument("--native", action="store_true",
                    help="Qwen3 14B: build the adapter into the model, one at a time, and let vLLM adapt --spec")
    ap.add_argument("--adaptive", action="store_true", help="let vLLM choose how many drafts to verify; only without adapters")
    ap.add_argument("--max-seqs", type=int, default=None, help="answers running side by side; default: by model size")
    ap.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16",
                    help="float16 is for GPUs without bf16 (T4). Set RLVR_EVAL_DIR to keep those runs apart")
    ap.add_argument("--parts", type=int, default=1, metavar="P",
                    help="draw the samples of every problem in P rounds and save each, so a lost machine costs one round")
    args = ap.parse_args()
    if args.native and args.spec is None:
        args.spec = 1
    if args.adaptive and (args.spec is None or args.arms != ["base"]):
        ap.error("--adaptive needs --spec and no adapters")
    if args.native and (audit.MODELS[args.model] != audit.MODELS["student"] or not args.check):
        ap.error("--native is for the 14B student and needs --check")
    if args.dtype != "bfloat16" and not os.environ.get("RLVR_EVAL_DIR"):
        ap.error("--dtype float16 needs RLVR_EVAL_DIR: its results must not mix with the bf16 ones")
    if args.native and args.parts > 1:
        ap.error("--native cannot be combined with --parts: its adapter is only switched by generate()")
    if args.then and args.suite not in (["dev"], ["code_dev"]):
        ap.error("--then needs --suite dev or code_dev")

    arms = dict(a.split("=", 1) if "=" in a else (a, None) for a in args.arms)
    grid = [(s.split(":")[0], float(s.split(":")[1])) for s in args.settings]
    at = {f: [(v.split(":")[0], float(v.split(":")[1]))] for f, v in (x.split("=", 1) for x in args.at)}
    if set(at) - set(map(family, arms)) or at and args.then:
        ap.error("--at names an arm that is not in --arms, or was combined with --then")
    check = None
    llm, loras, items, resumed = None, {}, {}, [sorted(at.items())] if at else []

    def output(suite: str, arm: str, style: str, temp: float) -> tuple[Path, int]:
        n = args.n or n_samples(suite, arms[arm] is not None)
        name = args.model if arms[arm] is None else f"{args.model}+{arm}"
        return (audit.OUT_DIR / "generations"
                / f"{name}__{suite}__{style}__T{temp}__s{args.seed}{audit.n_tag(n, temp)}.json.gz"), n if temp > 0 else 1

    def start_engine() -> None:
        nonlocal llm, check
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        from src.eval_harness.model_loader import AdapterSpec, export_adapters_as_peft_dir

        tmp, rank, kw = Path(tempfile.mkdtemp(prefix="lora_")), 1, {}
        for i, (arm, pt) in enumerate((a, p) for a, p in arms.items() if p is not None):
            # this checkpoint is a vision model, whose language part sits one level deeper than in the training code
            names = ("model.layers.", "model.language_model.layers.") if args.model == "qwen35_9b" else None
            d, r = export_adapters_as_peft_dir([AdapterSpec(path=pt)], tmp / arm, rename=names)
            loras[arm], rank = arm if args.native else LoRARequest(arm, i + 1, d), max(rank, r)
        if loras and not args.native:
            kw = {"enable_lora": True, "max_loras": min(len(loras), 16), "max_cpu_loras": len(loras) + 1,
                  "max_lora_rank": next(r for r in (1, 8, 16, 32, 64) if r >= rank)}
        mem = audit.engine_memory(args.model, args.gpu_mem_util)
        mem["max_num_seqs"] = args.max_seqs or mem["max_num_seqs"]
        kw |= speculation(args.spec, mem["max_num_seqs"], adaptive=args.native or args.adaptive)
        if args.spec is not None:
            kw["compilation_config"] = graph_limits(args.spec, mem["max_num_seqs"])
        common = dict(model=audit.MODELS[args.model], dtype=args.dtype, max_model_len=args.max_tokens + 2048,
                      seed=audit.engine_seed(args.model, sorted(arms), args.suite, args.then, grid, args.seed, *resumed),
                      enable_prefix_caching=True, **mem, **kw)
        if args.native:
            from src.eval_harness.native_adapter import build_llm

            llm = build_llm(paths={a: p for a, p in arms.items() if p}, rank=rank, host_embed=True, **common)
        else:
            llm = LLM(**common)
        if args.check and loras:
            check = check_adapters(llm, loras, audit.MODELS[args.model], {a: p for a, p in arms.items() if p is not None},
                                   [audit.build_prompt(it["problem"], grid[0][0]) for it in load_suite(args.suite[0])[:2]],
                                   args.dtype, background=True)

    def checked() -> None:
        """Called before anything is saved: waits for the check that runs beside the engine."""
        nonlocal check
        if check:
            check.wait()
            check = None

    def sampling(suite: str, arm: str, style: str, temp: float, n: int):
        from vllm import SamplingParams

        rules = audit.stop_rules(style, args.model, suite)
        if style in ("harness", "abel") and arms[arm]:  # an adapter may end with the chat stop token it was trained with
            rules["stop_token_ids"] = audit.stop_rules("simplerl", args.model).get("stop_token_ids")
        return SamplingParams(n=n, temperature=temp, top_p=0.95, max_tokens=args.max_tokens, **rules)

    def run_in_parts(todo: list[tuple]) -> None:
        """The same samples in several calls. A finished round survives a crash; the rest is then drawn from a new stream."""
        def share(n: int, k: int) -> int:
            return n // args.parts + (k < n % args.parts)

        def part(out: Path, k: int) -> Path:
            return out.with_name(f"{out.name}.part{k}of{args.parts}")

        def same(job: tuple, d: dict) -> bool:
            return (d["repo"], d["max_tokens"], d.get("dtype", "bfloat16"), d["adapter_sha"]) == (
                audit.MODELS[args.model], args.max_tokens, args.dtype, audit.file_hash(arms[job[1]]) if arms[job[1]] else None)

        saved = {}
        for job in todo:
            for k in range(args.parts):
                if part(job[4], k).exists():
                    saved[job[4], k] = json.loads(part(job[4], k).read_text())
                    if not same(job, saved[job[4], k]):
                        sys.exit(f"{part(job[4], k).name} was made with other settings. Move it away.")
        if saved and llm is None:  # the same engine seed would repeat the random numbers of the saved rounds
            resumed.append(sorted((p.name, k) for p, k in saved))
        rounds = []  # (part, jobs, prompts, params, adapters); T=0 answers go first, in a call of their own
        for k in range(args.parts):
            for greedy in (True, False):
                now = [job for job in todo if share(job[5], k) and (job[4], k) not in saved and (job[3] == 0) == greedy]
                if not now:
                    continue
                prompts, params, reqs = [], [], []
                for suite, arm, style, temp, out, n in now:
                    items.setdefault(suite, load_suite(suite))
                    prompts += [audit.build_prompt(it["problem"], style) for it in items[suite]]
                    params += [sampling(suite, arm, style, temp, share(n, k))] * len(items[suite])
                    reqs += [loras.get(arm)] * len(items[suite])
                rounds.append((k, now, prompts, params, reqs))
        if rounds and llm is None:
            start_engine()
            rounds = [(k, now, prompts, params, [loras.get(job[1]) for job in now for _ in items[job[0]]])
                      for k, now, prompts, params, _ in rounds]  # the adapters exist only now
        t0 = time.time()

        def save(k: int, now: list[tuple], outs: list) -> None:
            nonlocal t0
            checked()
            tok, wall, at = llm.get_tokenizer(), round(time.time() - t0, 1), 0
            t0 = time.time()
            for suite, arm, style, temp, out, n in now:
                mine, at = outs[at:at + len(items[suite])], at + len(items[suite])
                d = {"repo": audit.MODELS[args.model], "max_tokens": args.max_tokens, "dtype": args.dtype, "wall_sec": wall / len(now),
                     "adapter_sha": audit.file_hash(arms[arm]) if arms[arm] else None,
                     "samples": [[audit.sample_record(o, tok) for o in r.outputs] for r in mine]}
                path = part(out, k)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_name(path.name + ".tmp").write_text(json.dumps(d), encoding="utf-8")
                path.with_name(path.name + ".tmp").replace(path)
                saved[out, k] = json.loads(path.read_text())
            n_tok = sum(len(o.token_ids) for r in outs for o in r.outputs)
            print(f"[eval] round {k + 1}/{args.parts}: {n_tok} tokens, saved {wall}s after the one before", flush=True)

        sampled = [r for r in rounds if r[1][0][3] > 0]
        for k, now, prompts, params, reqs in rounds:
            if now[0][3] == 0:
                save(k, now, generate(llm, prompts, params, reqs if loras else None))
        if sampled:
            for i, outs in generate_rounds(llm, [(p, sp, q if loras else None) for _, _, p, sp, q in sampled],
                                           waves=args.spec is not None):
                save(sampled[i][0], sampled[i][1], outs)
        for suite, arm, style, temp, out, n in todo:
            items.setdefault(suite, load_suite(suite))
            got = [saved[out, k] for k in range(args.parts) if share(n, k)]
            audit.write_generations(out, {
                "model": out.name.split("__")[0], "repo": audit.MODELS[args.model], "adapter": arms[arm],
                "adapter_sha": got[0]["adapter_sha"], "n": n, "stage": suite, "prompt": style, "temperature": temp,
                "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed, "dtype": args.dtype,
                "example_prompt": audit.build_prompt(items[suite][0]["problem"], style),
                "wall_sec": round(sum(d["wall_sec"] for d in got), 1), "wall_sec_shared_by": 1, "spec": args.spec,
                "rows": [{**it, "samples": [s for d in got for s in d["samples"][i]]} for i, it in enumerate(items[suite])]})
            print(f"[eval] wrote {out.name}", flush=True)
            for k in range(args.parts):
                part(out, k).unlink(missing_ok=True)

    def run(jobs: list[tuple[str, str, str, float]]) -> None:
        """Generate every (suite, arm, prompt, temperature) that does not exist yet, in one call."""
        todo = []
        for suite, arm, style, temp in jobs:
            out, n = output(suite, arm, style, temp)
            sha = {"adapter_sha": audit.file_hash(arms[arm])} if arms[arm] else {}
            if not audit.already_done(out, repo=audit.MODELS[args.model], max_tokens=args.max_tokens, n=n,
                                      dtype=args.dtype, **sha):
                todo.append((suite, arm, style, temp, out, n))
            elif llm is None:  # an engine started now must not repeat the random numbers of the one that made this file
                resumed.append(out.name)
        if not todo:
            return
        if args.parts > 1:
            return run_in_parts(todo)
        if llm is None:
            start_engine()
        prompts, params, reqs = [], [], []
        for suite, arm, style, temp, out, n in todo:
            items.setdefault(suite, load_suite(suite))
            prompts += [audit.build_prompt(it["problem"], style) for it in items[suite]]
            params += [sampling(suite, arm, style, temp, n)] * len(items[suite])
            reqs += [loras.get(arm)] * len(items[suite])
        t0 = time.time()
        outs = generate(llm, prompts, params, reqs if loras else None, waves=args.spec is not None)
        tok = llm.get_tokenizer()
        wall, at = round(time.time() - t0, 1), 0
        n_tok = sum(len(o.token_ids) for r in outs for o in r.outputs)
        for suite, arm, style, temp, out, n in todo:
            part, at = outs[at:at + len(items[suite])], at + len(items[suite])
            checked()
            audit.write_generations(out, {
                "model": out.name.split("__")[0], "repo": audit.MODELS[args.model], "adapter": arms[arm],
                "adapter_sha": audit.file_hash(arms[arm]) if arms[arm] else None, "n": n, "stage": suite,
                "prompt": style, "temperature": temp, "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed,
                "dtype": args.dtype, "example_prompt": audit.build_prompt(items[suite][0]["problem"], style), "wall_sec": wall,
                "wall_sec_shared_by": len(todo), "spec": args.spec,
                "rows": [{**it, "samples": [audit.sample_record(o, tok) for o in r.outputs]}
                         for it, r in zip(items[suite], part)]})
            print(f"[eval] wrote {out.name}", flush=True)
        print(f"[eval] {n_tok} tokens in {wall}s ({n_tok / max(wall, 0.1):.0f} tok/s)", flush=True)

    run([(s, a, style, temp) for s in args.suite for a in arms for style, temp in at.get(family(a), grid)])
    if args.then:
        from analyze_v2 import grade_many, preference

        grades = grade_many([output(args.suite[0], a, *g)[0] for a in arms for g in grid])
        jobs = []
        for fam in dict.fromkeys(map(family, arms)):
            members = [a for a in arms if family(a) == fam]
            acc = {g: round(sum(grades[output(args.suite[0], a, *g)[0]] for a in members) / len(members), 9) for g in grid}
            best = max(acc, key=lambda g: preference(acc[g], *g))
            print(f"[eval] {fam}: best on held-out problems {best[0]} T={best[1]} ({100 * acc[best]:.1f})", flush=True)
            jobs += [(s, a, *best) for s in args.then for a in members]
        run(jobs)
    if args.knowledge:
        if llm is None:
            start_engine()
        checked()
        knowledge(llm, loras, arms, args.model)


if __name__ == "__main__":
    main()
