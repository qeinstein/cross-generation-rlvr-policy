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
from eval_v2 import SUITES, load_suite  # noqa: E402
from src.eval_harness import code_suites  # noqa: E402
from src.eval_harness.drafting import generate, graph_limits, speculation  # noqa: E402


def out_path(args, temperature: float) -> Path:
    tag = f"__lam{args.lam:g}" + audit.n_tag(args.n, temperature) + (f"__first{args.limit}" if args.limit else "")
    return (audit.OUT_DIR / "generations"
            / f"{args.name}__{args.stage}__{args.prompt}__T{temperature}__s{args.seed}{tag}.json.gz")


def shared_vocab(args):
    from transformers import AutoTokenizer

    toks = [AutoTokenizer.from_pretrained(m) for m in (args.student, args.teacher_rl, args.teacher_base)]
    vocabs = [t.get_vocab() for t in toks]
    shared = min(len(v) for v in vocabs)
    ref = {i: s for s, i in vocabs[0].items() if i < shared}
    if any({i: s for s, i in v.items() if i < shared} != ref for v in vocabs[1:]):
        sys.exit("tokenizers differ: RAST as published needs one shared vocabulary")
    return toks[0], shared


def check_vllm(llm, args, shared: int, prompts: list[str]) -> None:
    """Greedy tokens and log-probs from the engine, against three independent forward passes in transformers."""
    import torch
    from transformers import AutoModelForCausalLM
    from vllm import SamplingParams

    from src.eval_harness.rast import rast_logits

    # Run a full batch, as the real runs do (vLLM uses a separate graph per batch size); compare the first four.
    outs = [(list(o.prompt_token_ids), list(o.outputs[0].token_ids), o.outputs[0].logprobs)
            for o in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=48, logprobs=0))][:4]
    lg = []
    for repo in (args.student, args.teacher_rl, args.teacher_base):
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)
        with torch.inference_mode():
            lg.append([m(torch.tensor([p + g])).logits[0, len(p) - 1:-1] for p, g, _ in outs])
        del m
    gaps, same, moved, total = [], 0, 0, 0
    for (_, g, lps), st, rl, ba in zip(outs, *lg):
        ref = torch.log_softmax(rast_logits(st, rl, ba, lam=args.lam, shared_vocab=shared), -1)
        gaps += [abs(float(ref[i, t]) - lps[i][t].logprob) for i, t in enumerate(g)]
        same += int((ref.argmax(-1) == torch.tensor(g)).sum())
        moved += int((st.argmax(-1) != torch.tensor(g)).sum())
        total += len(g)
    print(f"[rast] engine check: mean |log-prob gap| {sum(gaps) / total:.4f}, max {max(gaps):.4f}; same top token "
          f"{same}/{total}; differs from the student alone at {moved}/{total}", flush=True)
    if sum(gaps) / total > 0.08 or same < 0.95 * total:
        sys.exit("the vLLM engine does not match the reference formula")
    engine_ok(args).write_text(json.dumps({k: getattr(args, k) for k in ENGINE_MODE}), encoding="utf-8")


ENGINE_MODE = ("eager", "spec", "adaptive", "host_embed", "max_seqs")


def engine_ok(args) -> Path:
    """Records which engine mode passed --check for these models. Runs without --check use that mode only."""
    key = "_".join(m.split("/")[-1] for m in (args.student, args.teacher_rl, args.teacher_base))
    return audit.OUT_DIR / f"rast_engine_ok__{key}.json"


def run_vllm(args) -> None:
    todo = [(t, out_path(args, t)) for t in args.temperature if not audit.already_done(
        out_path(args, t), repo=args.student, teachers=[args.teacher_rl, args.teacher_base],
        max_tokens=args.max_tokens, n=args.n if t > 0 else 1)]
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
                    seed=audit.engine_seed(args.name, args.stage, [t for t, _ in todo], args.seed),
                    max_num_seqs=args.max_seqs, max_num_batched_tokens=args.max_batch_tokens, host_embed=args.host_embed,
                    **speculation(args.spec, args.max_seqs, args.adaptive),
                    **({"enforce_eager": True} if args.eager else {"compilation_config": {
                        "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", **graph_limits(args.spec, args.max_seqs)}}),
                    **({"gpu_memory_utilization": args.gpu_mem_util} if args.gpu_mem_util else {}))
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    items = load_suite(args.stage)[: args.limit]
    prompts = [audit.build_prompt(it["problem"], args.prompt) for it in items]
    if args.check:
        check_vllm(llm, args, shared, prompts[:args.max_seqs])
        if not todo:
            return
    params = [SamplingParams(n=args.n if temp > 0 else 1, temperature=temp, top_p=0.95, max_tokens=args.max_tokens,
                             **audit.stop_rules(args.prompt, suite=args.stage))
              for temp, _ in todo for _ in prompts]
    t0 = time.time()
    all_outs = generate(llm, prompts * len(todo), params, waves=args.spec is not None)
    wall = time.time() - t0
    ids = [i for r in all_outs for o in r.outputs for i in o.token_ids]
    print(f"[rast] {len(ids)} tokens in {wall:.0f}s ({len(ids) / wall:.0f} tok/s), "
          f"{sum(i >= shared for i in ids)} student-only tokens", flush=True)
    for k, (temp, out) in enumerate(todo):
        outs = all_outs[k * len(prompts):(k + 1) * len(prompts)]
        audit.write_generations(out, {
            "model": args.name, "repo": args.student, "stage": args.stage, "prompt": args.prompt, "temperature": temp,
            "top_p": 0.95, "max_tokens": args.max_tokens, "seed": args.seed, "example_prompt": prompts[0],
            "rast": vars(args), "teachers": [args.teacher_rl, args.teacher_base], "n": args.n if temp > 0 else 1,
            "wall_sec": round(wall, 1), "wall_sec_shared_by": len(todo),
            "rows": [{**it, "samples": [audit.sample_record(o, tok) for o in r.outputs]}
                     for it, r in zip(items, outs)]})
        print(f"[rast] wrote {out.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-rl", required=True)
    ap.add_argument("--teacher-base", required=True)
    ap.add_argument("--name", required=True, help="model label used in the output file name")
    ap.add_argument("--stage", choices=SUITES, required=True, help="dev = MATH train, confirm = MATH-500")
    ap.add_argument("--temperature", type=float, nargs="+", required=True)
    ap.add_argument("--prompt", default="simplerl", choices=("simplerl", *code_suites.STYLES))
    ap.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    ap.add_argument("--lam", type=float, default=1.0)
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
    if args.engine == "hf" and args.prompt != "simplerl":
        ap.error("the hf engine only knows the maths prompt")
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
