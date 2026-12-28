#!/usr/bin/env python3
"""Step 1: why does SimpleRL-14B score 58 on MATH-500 here when RAST reports 78?

Two stages, so the test set is never used to pick a setting:

  dev      Held-out MATH *train* problems, stratified to MATH-500's level mix (MATH-500 problems removed).
           2x2 grid: prompt {harness, simplerl} x temperature {0.7, 1.0}.
  confirm  MATH-500, two settings fixed in advance: the old harness setting, and SimpleRL-Zoo's published one
           (qwen-boxed prompt, T=1.0, top_p=0.95; capped at 4096 tokens, not their 16000). Nothing is selected here.

Only prompt and temperature need separate generations. The rest is measured on the same samples:
  token limit   a long sample cut to its first N tokens has the same distribution as sampling with max_tokens=N
  stop strings  fraction of outputs ended by a harness stop string before any \\boxed{} appeared
  extraction    last \\boxed{} (harness) vs first \\boxed{} vs last-number fallback (as SimpleRL's parser does)
  grading       harness matcher (v1) vs math_grader_v2, which also accepts units, degree signs and similar variants

`gen` needs a GPU and archives every raw output. `score` is CPU-only and can be re-run freely.
SimpleRL was itself trained on MATH/GSM8K train problems, so teacher *dev* accuracy may be inflated: use dev for
differences between settings, and `confirm` for absolute numbers.

  python scripts/step1_teacher_eval_audit.py gen --model teacher --stage dev
  python scripts/step1_teacher_eval_audit.py score
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import random
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_harness import code_suites  # noqa: E402
from src.eval_harness.benchmarks import format_math_prompt  # noqa: E402
from src.eval_harness.drafting import generate, graph_limits, speculation  # noqa: E402
from src.eval_harness.math_grader_v2 import math_answers_match_v2  # noqa: E402
from src.eval_harness.verifiers import extract_boxed, math_answers_match  # noqa: E402

# Runs in another number format (float16 on a T4) go to a folder of their own, so they are never compared with bf16 runs.
OUT_DIR = Path(os.environ.get("RLVR_EVAL_DIR") or REPO_ROOT / "results" / "step1_teacher_eval")

MODELS = {
    "teacher": "hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo",
    "teacher_7b": "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo",  # fits a 24GB L4 in bf16; the 14B does not
    "teacher_base": "Qwen/Qwen2.5-14B",
    "teacher_7b_base": "Qwen/Qwen2.5-7B",
    "student": "Qwen/Qwen3-14B-Base",
    "student_1.7b": "Qwen/Qwen3-1.7B-Base",
    # Bases with a published RL version trained the same way: a real RL reference that costs us no training.
    "q25_1.5b": "Qwen/Qwen2.5-1.5B",
    "rl_1.5b": "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo",
    "llama_8b": "NousResearch/Meta-Llama-3.1-8B",
    "rl_llama_8b": "hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo",
    "mistral_7b": "mistralai/Mistral-7B-v0.1",
    "rl_mistral_7b": "hkust-nlp/Mistral-7B-v0.1-SimpleRL-Zoo",
    "qwen35_9b": "Qwen/Qwen3.5-9B-Base",
    "qwen3_8b": "Qwen/Qwen3-8B-Base",
    "olmo_7b": "allenai/Olmo-3-1025-7B",
    "rl_olmo_7b": "allenai/Olmo-3-7B-RL-Zero-Math",
    "code_7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "rl_code_7b": "TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule",
}

# Verbatim "qwen-boxed" from hkust-nlp/simpleRL-reason (v1), examples/simplelr_math_eval/utils.py. A literal, not
# tokenizer.apply_chat_template: Qwen3's template has no default system message, so the prompts would differ by model.
SIMPLERL_PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
# SimpleRL's simple prompt ("abel"), used to train Qwen2.5-0.5B/1.5B, Llama-3.1-8B and Mistral-7B.
ABEL_PROMPT = "Question:\n{input}\nAnswer:\nLet's think step by step.\n"
ABEL_STOPS = ["\nQuestion:", "\nQuestion ", "\nProblem:"]  # widened 2026-12-23, before any run with this prompt
# The chat template of allenai/Olmo-3-7B-RL-Zero-Math, i.e. the prompt it was trained with. It asks for no box.
OLMO_PROMPT = (
    "Solve the following math problem step by step. The last line of your response should be the answer to the problem "
    "in form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{input}\n\n"
    "Remember to put your answer on its own line after \"Answer:\""
)
MATH_PROMPTS = {"simplerl": SIMPLERL_PROMPT, "abel": ABEL_PROMPT, "olmo": OLMO_PROMPT}
HARNESS_STOPS = ["\n\nProblem:", "\nProblem:", "\n\nQuestion:", "\n\nExercise:"]
# These checkpoints list only <|endoftext|> as EOS, so ChatML outputs would run past <|im_end|> without this.
# A string stop would not work: vLLM strips special tokens from the text it matches against.
CHATML_STOP_IDS = [151645, 151643]
# <|im_end|> and <|endoftext|> have other ids in these vocabularies.
# Llama 3 has <|eot_id|> and <|end_of_text|>. The base stops only at the second; an adapter learns that both mean "stop here".
OTHER_CHATML_STOP_IDS = {"llama_8b": [128009, 128001], "rl_llama_8b": [128009, 128001], "qwen35_9b": [248046, 248044], "olmo_7b": [100265, 100257], "rl_olmo_7b": [100265, 100257]}

LIMITS = [768, 2048, 4096]
STAGES = {
    "dev": {"max_tokens": 4096, "n": 4,
            "settings": [("harness", 0.7), ("harness", 1.0), ("simplerl", 0.7), ("simplerl", 1.0)]},
    # First launched at 16000 tokens, n=8, and stopped before any score was seen: on a 24GB L4 the ~2% of outputs that
    # never terminate filled the KV cache. On dev, accuracy moved <=0.3 points between 2048 and 4096 tokens.
    "confirm": {"max_tokens": 4096, "n": 4, "settings": [("simplerl", 1.0), ("harness", 0.7)]},
}


def build_prompt(problem: str, style: str) -> str:
    if style in MATH_PROMPTS:
        return MATH_PROMPTS[style].format(input=problem)
    if style in code_suites.STYLES:
        return code_suites.build_prompt(problem, style)
    if style == "harness":
        return format_math_prompt(problem)
    raise ValueError(f"unknown prompt style {style}")


def stop_rules(style: str, model: str = "", suite: str = "") -> dict:
    """Stop settings for vLLM. Every model's own end-of-text token always stops too."""
    if style == "code_completion":
        # adapters and RAST learn from chat answers, so they may end with the chat stop token here too
        return {"stop": code_suites.stop_strings(suite), "stop_token_ids": CHATML_STOP_IDS}
    if style == "simplerl" and "Llama" in MODELS.get(model, ""):
        return {"stop": ["<|im_end|>"], "stop_token_ids": OTHER_CHATML_STOP_IDS[model]}  # the string is ordinary text to Llama, whose vocabulary has no such token
    if style in ("simplerl", "code_chat", "olmo"):  # after "olmo" too: adapted Qwen students may end with either token
        return {"stop_token_ids": OTHER_CHATML_STOP_IDS.get(model, CHATML_STOP_IDS),
                **({"stop": ["\nSolve the following math problem"]} if style == "olmo" else {})}
    return {"stop": ABEL_STOPS if style == "abel" else HARNESS_STOPS,
            **({"stop_token_ids": OTHER_CHATML_STOP_IDS[model]} if style == "abel" and "Llama" in MODELS.get(model, "") else {})}


def load_problems(stage: str, n_dev: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    test = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    if stage == "confirm":
        return [{"id": r["unique_id"], "problem": r["problem"], "gold": r["answer"], "level": int(r["level"])}
                for r in test]

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip())

    seen = {norm(r["problem"]) for r in test}
    by_level: dict[int, list[dict]] = {}
    for i, r in enumerate(load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")):
        gold, lvl = extract_boxed(r["solution"]), re.search(r"\d", str(r["level"]))
        if gold and lvl and norm(r["problem"]) not in seen:
            by_level.setdefault(int(lvl.group()), []).append(
                {"id": f"math_train_{i}", "problem": r["problem"], "gold": gold, "level": int(lvl.group())})
    rng = random.Random(seed)
    items: list[dict] = []
    for lvl, cnt in sorted(Counter(int(r["level"]) for r in test).items()):
        items += rng.sample(by_level[lvl], round(n_dev * cnt / len(test)))
    return items


def sample_record(o, tok) -> dict:
    ids = list(o.token_ids)
    return {"text": o.text, "n_tokens": len(ids), "finish": o.finish_reason, "stop_reason": o.stop_reason,
            # Text under each shorter limit; None means the output already fits.
            "cut": {str(m): tok.decode(ids[:m], skip_special_tokens=True) if len(ids) > m else None for m in LIMITS}}


def engine_seed(*what) -> int:
    """One random stream per engine, different for every combination of model, arms, suites and run seed.

    Requests carry no seed of their own: in vLLM 0.35 that makes top-p sampling twice as slow (10.4k against 20.3k
    tokens/s for the 1.7B model). Reruns are therefore not bit-identical, which is why every answer is saved.
    """
    return zlib.crc32(repr(what).encode()) & 0x7FFFFFFF


def engine_memory(model: str, util: float | None = None) -> dict:
    """vLLM sizes its KV cache best when utilisation is unset (it measures free memory after warm-up).

    A 14B in bf16 leaves room for about 100 running answers on 40 GB; admitting more only causes evictions.
    """
    big = "14B" in MODELS[model]
    return {"max_num_seqs": 112 if big else 512, **({"gpu_memory_utilization": util} if util else {})}


def cpu_cores() -> int:
    """Cores this container may use. Inside one, torch sees the whole host and starts far too many threads."""
    try:  # knows every kind of container limit, but is not installed on the laptop
        from vllm.utils.torch_utils import available_cpu_count

        return max(1, int(available_cpu_count()))
    except ImportError:
        pass
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        n = n if quota == "max" else min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


def reference_model(repo: str, load, dtype=None):
    """A model on the CPU for checking an engine: float32 if it fits in memory, else bf16.

    float32 is the more exact reference, and about 5 times faster on CPUs without bf16 instructions.
    """
    import psutil
    import torch

    beside_engine = multiprocessing.parent_process() is not None
    torch.set_num_threads(max(1, cpu_cores() - (4 if beside_engine else 0)))
    size = re.search(r"(\d+(?:\.\d+)?)B", repo.split("/")[-1])
    fits = size and psutil.virtual_memory().available > 5e9 * float(size.group(1))  # 4 bytes per weight and some room
    dtype = dtype or (torch.float32 if fits else torch.bfloat16)
    print(f"[check] reference {repo.split('/')[-1]}: {str(dtype).split('.')[-1]}, {torch.get_num_threads()} threads", flush=True)
    return load(repo, dtype)


def n_tag(n: int, temp: float) -> str:
    return "" if n == 4 or temp == 0 else f"__n{n}"


def already_done(path: Path, **want) -> bool:
    """True if this output exists with the same settings; stop if it exists with different ones."""
    if not path.exists():
        return False
    with gzip.open(path, "rt", encoding="utf-8") as f:
        have = json.load(f)
    have.setdefault("n", len(have["rows"][0]["samples"]))
    have.setdefault("dtype", "bfloat16")  # files from before float16 runs existed
    bad = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
    if bad:
        sys.exit(f"{path.name} was made with other settings (have, want): {bad}. Move it away or use another name.")
    print(f"[gen] exists, skipping: {path.name}", flush=True)
    return True


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def write_generations(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.replace(path)


def cmd_gen(args: argparse.Namespace) -> None:
    cfg = STAGES[args.stage]
    if args.settings:
        cfg = {**cfg, "settings": [(s.split(":")[0], float(s.split(":")[1])) for s in args.settings]}
    todo = []
    for style, temp in cfg["settings"]:
        path = OUT_DIR / "generations" / f"{args.model}__{args.stage}__{style}__T{temp}__s{args.seed}.json.gz"
        n = cfg["n"] if temp > 0 else 1
        if not already_done(path, repo=MODELS[args.model], max_tokens=cfg["max_tokens"], n=n, dtype="bfloat16"):
            todo.append((style, temp, path))
    if not todo:
        return

    from vllm import LLM, SamplingParams

    items = load_problems(args.stage, args.n_dev, 42)  # always the same held-out problems
    repo = MODELS[args.model]
    mem = engine_memory(args.model, args.gpu_mem_util)
    kw = speculation(args.spec, mem["max_num_seqs"])
    if args.spec is not None:
        kw["compilation_config"] = graph_limits(args.spec, mem["max_num_seqs"])
    llm = LLM(model=repo, dtype="bfloat16", max_model_len=cfg["max_tokens"] + 2048,
              seed=engine_seed(args.model, args.stage, [(style, temp) for style, temp, _ in todo], args.seed),
              enable_prefix_caching=True, **mem, **kw)
    tok = llm.get_tokenizer()
    prompts, params = [], []
    for style, temp, _ in todo:  # one call for all settings, so the GPU never idles on the last long answers of each
        sp = SamplingParams(n=cfg["n"] if temp > 0 else 1, temperature=temp, top_p=0.95, max_tokens=cfg["max_tokens"],
                            **stop_rules(style, args.model))
        prompts += [build_prompt(it["problem"], style) for it in items]
        params += [sp] * len(items)
    t0 = time.time()
    all_outs = generate(llm, prompts, params, waves=args.spec is not None)
    wall = round(time.time() - t0, 1)
    for k, (style, temp, path) in enumerate(todo):
        outs = all_outs[k * len(items):(k + 1) * len(items)]
        write_generations(path, {
            "model": args.model, "repo": repo, "stage": args.stage, "prompt": style, "temperature": temp,
            "top_p": 0.95, "max_tokens": cfg["max_tokens"], "seed": args.seed, "dtype": "bfloat16", "n": cfg["n"] if temp > 0 else 1,
            "example_prompt": build_prompt(items[0]["problem"], style), "wall_sec": wall, "wall_sec_shared_by": len(todo),
            "spec": args.spec, "rows": [{**it, "samples": [sample_record(o, tok) for o in req.outputs]} for it, req in zip(items, outs)]})
        print(f"[step1] wrote {path.name}", flush=True)
    print(f"[step1] {len(prompts)} prompts in {wall}s", flush=True)


# Scoring (CPU)

def last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d*\.?\d+", text.replace(",", ""))
    return nums[-1] if nums else None


def first_boxed(text: str) -> str | None:
    i = text.find("\\boxed{")
    if i < 0:
        return None
    j = text.find("\\boxed{", i + 1)
    return extract_boxed(text[i:j] if j > 0 else text[i:])


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(per_problem: list[float], n_boot: int = 4000) -> list[float]:
    """95% CI, resampling problems (samples of one problem are not independent)."""
    import numpy as np

    x = np.asarray(per_problem, dtype=float)
    idx = np.random.default_rng(0).integers(0, len(x), (n_boot, len(x)))
    return [round(100 * float(v), 1) for v in np.percentile(x[idx].mean(1), [2.5, 97.5])]


def score_file(path: Path) -> tuple[dict, dict[str, dict[str, float]], list[dict]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    limits = [m for m in LIMITS if m < d["max_tokens"]] + [d["max_tokens"]]
    table, by_problem, failures = {}, {}, []
    for lim in limits:
        cols: dict[str, list[list[float]]] = {}
        for row in d["rows"]:
            acc: dict[str, list[float]] = {}
            for s in row["samples"]:
                cut = s["cut"].get(str(lim))
                text = s["text"] if cut is None else cut
                truncated = cut is not None or s["finish"] == "length"
                pred = extract_boxed(text)
                strict = math_answers_match(pred, row["gold"])
                ok = math_answers_match_v2(pred, row["gold"])
                vals = {
                    "acc_harness_grader": strict, "acc_grader_v2": ok,
                    "acc_first_boxed": math_answers_match(first_boxed(text), row["gold"]),
                    "acc_last_number_fallback": ok if pred is not None else math_answers_match_v2(last_number(text), row["gold"]),
                    "truncated": truncated, "boxed": pred is not None,
                    "stopped_by_string_before_box": (not truncated and isinstance(s["stop_reason"], str)
                                                     and pred is None),
                }
                for k, v in vals.items():
                    acc.setdefault(k, []).append(float(v))
                if lim == limits[-1] and not strict:
                    failures.append({"id": row["id"], "level": row["level"], "problem": row["problem"],
                                     "gold": row["gold"], "pred": pred, "grader_v2_ok": ok,
                                     "n_tokens": s["n_tokens"], "finish": s["finish"],
                                     "stop_reason": s["stop_reason"], "text": text})
            for k, v in acc.items():
                cols.setdefault(k, []).append(v)
        r = {k: round(100 * mean(mean(v) for v in rows), 1) for k, rows in cols.items()}
        r["acc_grader_v2_ci95"] = bootstrap_ci([mean(v) for v in cols["acc_grader_v2"]])
        r["acc_harness_grader_ci95"] = bootstrap_ci([mean(v) for v in cols["acc_harness_grader"]])
        r["mean_tokens"] = round(mean(min(s["n_tokens"], lim) for row in d["rows"] for s in row["samples"]), 1)
        table[str(lim)] = r
        by_problem[str(lim)] = {g: {row["id"]: mean(v) for row, v in zip(d["rows"], cols[c])}
                                for g, c in (("old", "acc_harness_grader"), ("v2", "acc_grader_v2"))}
    meta = {k: d[k] for k in ("model", "stage", "prompt", "temperature", "max_tokens", "seed", "wall_sec")}
    return {**meta, "by_token_limit": table}, by_problem, failures


def cmd_score(args: argparse.Namespace) -> None:
    files = sorted(p for p in (OUT_DIR / "generations").glob("*.json.gz")
                   if p.name.split("__")[1] not in code_suites.SUITES)  # code is graded by running it: analyze_v2.py
    if not files:
        sys.exit(f"no generations in {OUT_DIR / 'generations'}; run `gen` first")
    report: dict = {"runs": {}, "paired_differences": {}}
    scores = {}
    for path in files:
        name = path.name.removesuffix(".json.gz")
        report["runs"][name], scores[name], failures = score_file(path)
        for lim, r in report["runs"][name]["by_token_limit"].items():
            print(f"{name} @{lim}: acc={r['acc_harness_grader']} {r['acc_harness_grader_ci95']} "
                  f"grader_v2={r['acc_grader_v2']} {r['acc_grader_v2_ci95']} first_box={r['acc_first_boxed']} "
                  f"fallback={r['acc_last_number_fallback']} truncated={r['truncated']} boxed={r['boxed']} "
                  f"stopped_early={r['stopped_by_string_before_box']} tokens={r['mean_tokens']}", flush=True)
        # A fixed-seed random sample, one per problem, so the hand-read is not cherry-picked.
        random.Random(0).shuffle(failures)
        picked = list({f["id"]: f for f in failures}.values())[:20]
        lines = [f"# {name}: {len(picked)} random failures of {len(failures)}\n"]
        for i, f in enumerate(picked, 1):
            lines.append(f"## {i}. {f['id']} (level {f['level']})\n\ngold `{f['gold']}` | extracted `{f['pred']}` | "
                         f"grader v2 match: {f['grader_v2_ok']} | {f['n_tokens']} tokens | "
                         f"finish={f['finish']} stop={f['stop_reason']!r}\n\n**Problem**\n\n{f['problem']}\n\n"
                         f"**Output**\n\n~~~~text\n{f['text']}\n~~~~\n")
        fpath = OUT_DIR / "failures" / f"{name}.md"
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text("\n".join(lines), encoding="utf-8")

    # One factor at a time against the old harness setting, paired by problem.
    for name, run in report["runs"].items():
        if (run["prompt"], run["temperature"]) != ("harness", 0.7):
            continue
        ref = scores[name]["768"]
        for other, orun in report["runs"].items():
            if any(orun[k] != run[k] for k in ("model", "stage", "seed")):
                continue
            for lim, sc in scores[other].items():
                if other == name and lim == "768":
                    continue
                for grader, tag in (("old", ""), ("v2", " (grader v2)")):
                    diff = [sc[grader][p] - ref[grader][p] for p in ref[grader]]
                    report["paired_differences"][f"{other} @{lim} minus {name} @768{tag}"] = {
                        "points": round(100 * mean(diff), 1), "ci95": bootstrap_ci(diff)}
    out = OUT_DIR / "summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}\nwrote failure samples to {OUT_DIR / 'failures'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="generate (GPU)")
    g.add_argument("--model", choices=MODELS, required=True)
    g.add_argument("--stage", choices=STAGES, required=True)
    g.add_argument("--settings", nargs="+", metavar="PROMPT:TEMP",
                   help="override the stage's settings, e.g. simplerl:0.3 (temperature 0 uses one sample)")
    g.add_argument("--n-dev", type=int, default=300)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--gpu-mem-util", type=float, default=None, help="leave unset on a dedicated GPU")
    g.add_argument("--spec", type=int, default=None, metavar="K",
                   help="draft K tokens per step from finished answers (same distribution, faster). 0 = only while "
                        "the last answers finish. Default: off")
    g.set_defaults(fn=cmd_gen)
    s = sub.add_parser("score", help="score saved generations (CPU)")
    s.set_defaults(fn=cmd_score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
