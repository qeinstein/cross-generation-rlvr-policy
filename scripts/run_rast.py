#!/usr/bin/env python3
"""Decode-time RAST evaluation (the reference for "retention" in plan.md).

Writes the same generation files as scripts/step1_teacher_eval_audit.py, so its `score` command grades them.

Two engines with the same formula. `vllm` (default) runs the three models inside one vLLM engine. `hf` is the simple
reference version in transformers: far slower, but it can spread the models over GPUs and resumes after a crash.

  python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo \\
      --teacher-base Qwen/Qwen2.5-7B --name rast_7b_to_1.7b --stage dev --temperature 0.7 1.0 --check

All three models are loaded in bf16: 7B->1.7B needs about 35 GB (one A100). 14B->14B needs about 89 GB of weights
alone, so it needs several GPUs: --tensor-parallel 4 (vllm) or --devices 0 1 1 (hf).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

import step1_teacher_eval_audit as audit  # noqa: E402
from eval_v2 import SAMPLES, SUITES, load_suite  # noqa: E402
from src.eval_harness import code_suites  # noqa: E402
from src.eval_harness.drafting import generate, generate_rounds, graph_limits, speculation  # noqa: E402


def out_path(args, temperature: float, prompt: str | None = None, stage: str | None = None, n: int | None = None) -> Path:
    tag = f"__lam{args.lam:g}" + audit.n_tag(n or args.n, temperature) + (f"__first{args.limit}" if args.limit else "")
    return (audit.OUT_DIR / "generations"
            / f"{args.name}__{stage or args.stage}__{prompt or args.prompt[0]}__T{temperature}__s{args.seed}{tag}.json.gz")


def shared_vocab(args):
    from transformers import AutoTokenizer

    toks = [AutoTokenizer.from_pretrained(m) for m in (args.student, args.teacher_rl, args.teacher_base)]
    vocabs = [t.get_vocab() for t in toks]
    shared = min(len(v) for v in vocabs)
    ref = {i: s for s, i in vocabs[0].items() if i < shared}
    if any({i: s for s, i in v.items() if i < shared} != ref for v in vocabs[1:]):
        sys.exit("tokenizers differ: RAST as published needs one shared vocabulary")
    return toks[0], shared


def check_vllm(llm, args, shared: int, prompts: list[str]):
    """Greedy tokens and log-probs from the engine; the comparison runs beside it. Save nothing before its wait()."""
    from vllm import SamplingParams

    from src.eval_harness.background_check import BackgroundCheck

    # Run a full batch, as the real runs do (vLLM uses a separate graph per batch size); compare the first four.
    outs = [(list(o.prompt_token_ids), list(o.outputs[0].token_ids),
             [x[t].logprob for t, x in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)])
            for o in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=48, logprobs=0))][:4]
    return BackgroundCheck(judge_vllm, outs, (args.student, args.teacher_rl, args.teacher_base), args.lam, shared, args.dtype, args.clip, args.top)


def judge_vllm(outs: list[tuple], repos: tuple, lam: float, shared: int, dtype: str = "bfloat16",
               clip: float = 0.0, top: int = 0) -> None:
    """The engine's answers against three independent forward passes in transformers.

    SimpleRL's 7B is stored in float32 and rounding it to bf16 removes part of what RL changed. A bf16 engine is
    therefore compared with rounded weights; a float16 engine must match the weights as they are stored.
    """
    import torch
    from transformers import AutoModelForCausalLM

    from src.eval_harness.rast import rast_logits

    lg = []
    for repo in repos:
        m = audit.reference_model(repo, lambda r, d: AutoModelForCausalLM.from_pretrained(r, dtype=d),
                                  torch.float32 if dtype == "float16" else None)  # never a rounded reference for float16
        with torch.inference_mode():
            for w in m.parameters() if dtype == "bfloat16" else ():
                w.copy_(w.bfloat16())
            lg.append([m(torch.tensor([p + g])).logits[0, len(p) - 1:-1].float() for p, g, _ in outs])
        del m
    gaps, same, moved, total = [], 0, 0, 0
    for (_, g, lps), st, rl, ba in zip(outs, *lg):
        ref = torch.log_softmax(rast_logits(st, rl, ba, lam=lam, shared_vocab=shared, clip=clip, top=top), -1)
        gaps += [abs(float(ref[i, t]) - lps[i]) for i, t in enumerate(g)]
        same += int((ref.argmax(-1) == torch.tensor(g)).sum())
        moved += int((st.argmax(-1) != torch.tensor(g)).sum())
        total += len(g)
    print(f"[rast] engine check: mean |log-prob gap| {sum(gaps) / total:.4f}, max {max(gaps):.4f}; same top token "
          f"{same}/{total}; differs from the student alone at {moved}/{total}", flush=True)
    if not sum(gaps) / total <= 0.08 or same < 0.95 * total:
        sys.exit("the vLLM engine does not match the reference formula")


ENGINE_MODE = ("eager", "spec", "adaptive", "host_embed", "max_seqs", "dtype", "clip", "top")


def engine_ok(args) -> Path:
    """Records which engine mode passed --check for these models. Runs without --check use that mode only."""
    key = "_".join(m.split("/")[-1] for m in (args.student, args.teacher_rl, args.teacher_base))
    return audit.OUT_DIR / f"rast_engine_ok__{key}{'' if args.dtype == 'bfloat16' else '__' + args.dtype}{f'__clip{args.clip:g}_top{args.top}' if args.clip or args.top else ''}.json"


def run_vllm(args) -> None:
    def missing(jobs: list[tuple]) -> list[tuple]:
        """(stage, prompt, temperature, samples) -> the same plus the output file, without the finished ones."""
        out = [(*j, out_path(args, j[2], j[1], j[0], j[3])) for j in jobs]
        return [j for j in out if not audit.already_done(
            j[4], repo=args.student, teachers=[args.teacher_rl, args.teacher_base], max_tokens=args.max_tokens,
            n=j[3] if j[2] > 0 else 1)]

    def then() -> list[tuple]:
        """The --then suites at the best held-out setting."""
        from analyze_v2 import grade_many, preference

        files = {(p, t): out_path(args, t, p) for p in args.prompt for t in args.temperature}
        acc = grade_many(list(files.values()))
        best = max(files, key=lambda g: preference(acc[files[g]], *g))
        print(f"[rast] best on held-out problems: {best[0]} T={best[1]} ({100 * acc[files[best]]:.1f})", flush=True)
        return missing([(s, *best, SAMPLES[s]) for s in args.then])

    todo = missing([(args.stage, p, t, args.n) for p in args.prompt for t in args.temperature])
    if not todo and args.then and not args.check:
        todo = then()
    unchecked = args.check and not engine_ok(args).exists()  # e.g. on a new machine that already has the answers
    if not todo and not unchecked:
        return
    if not args.check:
        if not engine_ok(args).exists():
            sys.exit("no engine mode has passed --check for these models yet")
        mode = json.loads(engine_ok(args).read_text())
        for k in ENGINE_MODE:
            setattr(args, k, mode.get(k, getattr(args, k)))
    from src.eval_harness.rast_vllm import build_llm

    _, shared = shared_vocab(args)
    llm = build_llm(args.student, args.teacher_rl, args.teacher_base, lam=args.lam, shared_vocab=shared,
                    max_model_len=args.max_tokens + 2048, tensor_parallel_size=args.tensor_parallel,
                    seed=audit.engine_seed(args.name, [j[:4] for j in todo], args.then, args.seed),
                    max_num_seqs=args.max_seqs, max_num_batched_tokens=args.max_batch_tokens, host_embed=args.host_embed, dtype=args.dtype, clip=args.clip, top=args.top,
                    **speculation(args.spec, args.max_seqs, args.adaptive),
                    **({"enforce_eager": True} if args.eager else {"compilation_config": {
                        "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", **graph_limits(args.spec, args.max_seqs)}}),
                    **({"gpu_memory_utilization": args.gpu_mem_util} if args.gpu_mem_util else {}))
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    check = None
    if args.check:
        check = check_vllm(llm, args, shared, [audit.build_prompt(it["problem"], args.prompt[0]) for it in load_suite(args.stage)][:args.max_seqs])

    def checked() -> None:
        nonlocal check
        if check:
            check.wait()
            engine_ok(args).write_text(json.dumps({k: getattr(args, k) for k in ENGINE_MODE}), encoding="utf-8")
            check = None

    if not todo:
        checked()
    while todo:
        sample(args, llm, tok, shared, todo, SamplingParams, checked)
        todo = then() if args.then else []


def sample(args, llm, tok, shared: int, todo: list[tuple], SamplingParams, before_saving=lambda: None) -> None:
    """One queue for all sampled jobs, so the GPU stays full; each file is written as soon as its own answers are there."""
    items = {s: load_suite(s)[: args.limit] for s in dict.fromkeys(j[0] for j in todo)}
    todo = sorted(todo, key=lambda j: j[2] > 0)  # greedy answers first, on their own: mixed in they halve the sampling speed

    def requests(job: tuple) -> tuple:
        stage, style, temp, n, _ = job
        return ([audit.build_prompt(it["problem"], style) for it in items[stage]],
                [SamplingParams(n=n if temp > 0 else 1, temperature=temp, top_p=0.95, max_tokens=args.max_tokens,
                                **audit.stop_rules(style, suite=stage))] * len(items[stage]), None)

    def results():
        greedy = [j for j in todo if j[2] == 0]
        for j in greedy:
            yield j, generate(llm, *requests(j)[:2])
        sampled = todo[len(greedy):]
        if sampled:
            for k, outs in generate_rounds(llm, [requests(j) for j in sampled], waves=args.spec is not None):
                yield sampled[k], outs

    t0 = time.time()
    for (stage, style, temp, n, out), outs in results():
        wall, t0 = time.time() - t0, time.time()
        ids, first = [i for r in outs for o in r.outputs for i in o.token_ids], audit.build_prompt(items[stage][0]["problem"], style)
        print(f"[rast] {len(ids)} tokens, {wall:.0f}s after the one before, {sum(i >= shared for i in ids)} student-only tokens", flush=True)
        before_saving()
        broken = sum(len(o.token_ids) >= 20 and not any(o.token_ids[-20:]) for r in outs for o in r.outputs)
        print(f"[rast] {broken} answers end in repeated token 0 (what a float16 overflow looks like; expected 0)", flush=True)
        audit.write_generations(out, {
            "model": args.name, "repo": args.student, "stage": stage, "prompt": style, "temperature": temp,
            "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed, "example_prompt": first,
            "rast": vars(args), "teachers": [args.teacher_rl, args.teacher_base], "n": n if temp > 0 else 1,
            "wall_sec": round(wall, 1), "wall_sec_shared_by": 1, "ends_in_token_0": broken,
            "rows": [{**it, "samples": [audit.sample_record(o, tok) for o in r.outputs]}
                     for it, r in zip(items[stage], outs)]})
        print(f"[rast] wrote {out.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-rl", required=True)
    ap.add_argument("--teacher-base", required=True)
    ap.add_argument("--name", required=True, help="model label used in the output file name")
    ap.add_argument("--stage", choices=SUITES, required=True, help="dev = MATH train, confirm = MATH-500")
    ap.add_argument("--temperature", type=float, nargs="+", required=True)
    ap.add_argument("--prompt", nargs="+", default=["simplerl"], choices=("simplerl", *code_suites.STYLES))
    ap.add_argument("--then", choices=SUITES, nargs="+", default=[], metavar="SUITE",
                    help="afterwards, in the same engine: these suites at the best held-out setting, with their usual samples")
    ap.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=0.0, help="limit the shift to +-CLIP, as the compiler does. 0 = off")
    ap.add_argument("--top", type=int, default=0, help="only the student's TOP most likely tokens, as the compiler does. 0 = off")
    ap.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16",
                    help="float16 steps are 8 times finer: for teachers stored in float32, whose RL changes bf16 rounds away")
    ap.add_argument("--n", type=int, default=4, help="samples per problem")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="first N problems only, for a smoke test")
    ap.add_argument("--devices", nargs=3, default=["cuda:0"] * 3, metavar=("STUDENT", "RL", "BASE"))
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--gpu-mem-util", type=float, default=None)
    ap.add_argument("--max-seqs", type=int, default=40)
    ap.add_argument("--max-batch-tokens", type=int, default=1024, help="working memory grows with this; prompts are short")
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs: slower, for debugging")
    ap.add_argument("--spec", type=int, default=None, metavar="K",
                    help="draft K tokens per step from finished answers (same distribution, faster). 0 = only while "
                         "the last answers finish. Default: off")
    ap.add_argument("--adaptive", action="store_true", help="with --spec: vLLM chooses how many drafts to verify")
    ap.add_argument("--host-embed", action="store_true", help="keep the teachers' input embeddings in host memory")
    ap.add_argument("--check", action="store_true", help="compare vLLM's log-probs with plain forward passes (CPU)")
    args = ap.parse_args()
    if "__" in args.name:
        ap.error("--name must not contain '__'")
    if args.adaptive and (args.eager or args.spec is None):
        ap.error("--adaptive needs --spec and CUDA graphs")
    if args.engine == "hf" and args.prompt != ["simplerl"]:
        ap.error("the hf engine only knows the maths prompt")
    if (args.dtype == "float16") != ("float16" in args.name) or args.dtype == "float16" and args.engine != "vllm":
        ap.error("float16 needs the vllm engine, and exactly its runs have float16 in --name, to keep the answers apart")
    if bool(args.clip or args.top) != ("target" in args.name) or (args.clip or args.top) and args.engine != "vllm":
        ap.error("--clip and --top need the vllm engine, and exactly those runs have 'target' in --name")
    if args.engine == "vllm":
        return run_vllm(args)
    if len(args.temperature) != 1:
        ap.error("the hf engine takes one temperature")
    args.temperature = args.temperature[0]

    out = out_path(args, args.temperature)
    if out.exists():
        print(f"[rast] exists, skipping: {out.name}")
        return

    import torch
    from transformers import AutoModelForCausalLM

    from src.eval_harness.rast import generate_rast

    tok, shared = shared_vocab(args)
    devices = [f"cuda:{d}" if d.isdigit() else d for d in args.devices]
    models = [AutoModelForCausalLM.from_pretrained(m, dtype=torch.bfloat16).to(d).eval()
              for m, d in zip((args.student, args.teacher_rl, args.teacher_base), devices)]

    items = load_suite(args.stage)[: args.limit]
    prompts = [tok(audit.build_prompt(it["problem"], "simplerl"), add_special_tokens=False)["input_ids"]
               for it in items]
    # Similar lengths together: less padding.
    jobs = sorted(((i, k) for i in range(len(items)) for k in range(args.n)), key=lambda j: len(prompts[j[0]]))
    batches = [jobs[s:s + args.batch_size] for s in range(0, len(jobs), args.batch_size)]

    config = {k: v for k, v in vars(args).items() if k != "devices"}
    part = out.with_name(out.name.replace(".json.gz", ".partial.jsonl"))
    part.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, list] = {}
    if part.exists():
        lines = part.read_text(encoding="utf-8").split("\n")
        if json.loads(lines[0]) != config:
            sys.exit(f"{part} was started with different settings; move it away first")
        for ln in lines[1:-1]:  # the last piece is empty, or a line cut off by a crash
            rec = json.loads(ln)
            done[rec["batch"]] = rec["samples"]
        part.write_text("\n".join([lines[0]] + lines[1:-1]) + "\n", encoding="utf-8")
        print(f"[rast] resuming: {len(done)}/{len(batches)} batches already done", flush=True)
    else:
        part.write_text(json.dumps(config) + "\n", encoding="utf-8")

    t0, n_tok = time.time(), 0
    for b, batch in enumerate(batches):
        if b in done:
            continue
        res = generate_rast(*models, [prompts[i] for i, _ in batch], lam=args.lam, shared_vocab=shared,
                            stop_ids=audit.CHATML_STOP_IDS, max_new_tokens=args.max_tokens,
                            temperature=args.temperature, seed=args.seed * 100_003 + b)
        done[b] = [{"text": tok.decode(ids, skip_special_tokens=True), "n_tokens": len(ids), "finish": fin,
                    "stop_reason": None,
                    "cut": {str(m): tok.decode(ids[:m], skip_special_tokens=True) if len(ids) > m else None
                            for m in audit.LIMITS}} for ids, fin in res]
        n_tok += sum(len(ids) for ids, _ in res)
        with part.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"batch": b, "samples": done[b]}) + "\n")
        print(f"[rast] batch {b + 1}/{len(batches)}  {n_tok / (time.time() - t0):.0f} tok/s  "
              f"{time.time() - t0:.0f}s", flush=True)

    rows = [{**it, "samples": [None] * args.n} for it in items]
    for b, batch in enumerate(batches):
        for (i, k), s in zip(batch, done[b]):
            rows[i]["samples"][k] = s
    tmp = out.with_name(out.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"model": args.name, "repo": args.student, "stage": args.stage, "prompt": "simplerl",
                   "temperature": args.temperature, "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed,
                   "rast": config, "wall_sec": round(time.time() - t0, 1), "rows": rows}, f)
    tmp.replace(out)
    part.unlink()
    print(f"[rast] wrote {out}")


if __name__ == "__main__":
    main()
