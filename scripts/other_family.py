"""Qwen's RL as a small file in Llama-3.1-8B, against Llama's own normal RL (PREREGISTERED_LLAMA.md)

  python scripts/other_family.py problems ROUNDS.json OUT.json      # laptop: the judged problems with Llama's prompt, and stored answers for a check
  python scripts/other_family.py judge P.json OUT files --dir DIR   # GPU, vLLM: S, P and A (DIR holds q4_sft_s42.pt and q4_port_s42.pt)
  python scripts/other_family.py judge P.json OUT twin              # GPU, vLLM: R
  python scripts/other_family.py judge P.json OUT without --dir DIR # GPU, vLLM: B, the file made from Qwen before its RL
  python scripts/other_family.py shots P.json SHOTS.json            # laptop: P.json with the two sets of four examples
  python scripts/other_family.py judge SHOTS.json OUT shots         # GPU, vLLM: F and G, plain Llama that sees four examples first
  python scripts/other_family.py verdict P.json OUT                 # anywhere
"""
import argparse
import json
import re
import signal
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from votes import CAP, load, save, there  # noqa: E402

HOST, TWIN, FILES, WITHOUT = "NousResearch/Meta-Llama-3.1-8B", "hkust-nlp/Llama-3.1-8B-SimpleRL-Zoo", {"S": "q4_sft_s42.pt", "P": "q4_port_s42.pt"}, {"B": "q4_sftbase_s42.pt"}
SHOT_ROOM = 4096  # tokens for four examples and the problem


def problems(a: argparse.Namespace) -> None:
    import torch
    from step1_teacher_eval_audit import SIMPLERL_PROMPT, build_prompt

    head, tail = SIMPLERL_PROMPT.split("{input}"); out = []; tail = tail.replace("{{}}", "{}")
    for p in load(Path(a.rounds)):
        if p["n"] >= 4224:
            assert p["prompt"].startswith(head) and p["prompt"].endswith(tail); out.append({**p, "prompt": build_prompt(p["prompt"][len(head):-len(tail)], "abel")})
    c = torch.load(ROOT / "results/adapters_v2/7b_llama8b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)["seqs"]; q = [s for s in c if 200 <= s["g_len"] <= 600][:12]
    save(Path(a.out), {"problems": out, "check": [{"ids": s["ids"].tolist(), "p_len": int(s["p_len"])} for s in q]}); print(len(out), "problems,", len(q), "answers for the check")


def shots(a: argparse.Namespace) -> None:
    """Two pages of examples, chosen by a rule: G, the four published examples everybody uses for MATH; F, the first four answers of
    our own file (the Qwen RL model's, in the file's order) that are right, finished and at most 400 tokens long."""
    import torch
    from analyze_v2 import grade
    from datasets import load_dataset
    from step1_teacher_eval_audit import build_prompt
    from transformers import AutoTokenizer
    from src.eval_harness.math_grader_v2 import extract_boxed

    D = load(Path(a.problems)); tok = AutoTokenizer.from_pretrained(HOST); mine = []; gold = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train")["solution"]
    c = torch.load(ROOT / "results/adapters_v2/7b_llama8b/cache_rollouts_teacher_f16_s42_m2048_n1024.pt", map_location="cpu", weights_only=False)
    for i, s in zip(c["problem_ids"], c["seqs"], strict=True):
        text = tok.decode(s["ids"][s["p_len"]:], skip_special_tokens=True).strip()
        if len(mine) < 4 and s["g_len"] <= 400 and "\\boxed" in text and grade(text, extract_boxed(gold[int(i.rsplit("_", 1)[1])]), "abel"):
            mine.append(tok.decode(s["ids"][:s["p_len"]], skip_special_tokens=True) + text)
    G = [build_prompt(x["problem"], "abel") + x["solution"] for x in json.loads((ROOT / "scripts/minerva_four.json").read_text())]
    out = {k: "\n\n".join([*v, ""]) for k, v in (("F", mine), ("G", G))}; assert all(len(v) == 4 for v in (mine, G))
    norm = lambda t: re.sub(r"\W+", "", t.split("Question:")[-1].split("Answer:")[0]).lower()  # noqa: E731
    judged = {norm(p["prompt"]): p["id"] for p in D["problems"]}; same = [judged[norm(x)] for x in (*mine, *G) if norm(x) in judged]
    long = max(len(tok(out[k] + p["prompt"]).input_ids) for k in out for p in D["problems"]); assert long <= SHOT_ROOM, long
    save(Path(a.out), D | {"shots": out}); print({k: len(tok(v).input_ids) for k, v in out.items()}, "tokens of examples; longest prompt", long, "; examples that are judged problems:", same)


def rows(ps: list[dict], outs: list) -> list[dict]:
    from analyze_v2 import grade

    return [{"id": p["id"], "n": p["n"], "samples": [{"text": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason, "right": grade(c.text, p["gold"], "abel")} for c in o.outputs]} for p, o in zip(ps, outs, strict=True)]


def kinder(text: str, gold: str, finish: str) -> int:
    """A second marking for answers without a box, which three of the four arms mostly write: any of the readings below may be right. Two things
    get stricter: the last number of a cut-off answer counts for nothing, and an invented "Answer: C" no longer hides the real one."""
    from analyze_v2 import grade, stated_answer
    from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

    if "\\boxed" in text:
        return grade(text, gold, "abel")
    if not re.fullmatch(r"[A-E]", gold.strip()):
        text = re.sub(r"(?im)^\W*(?:the )?(?:correct |final )*(?:answer|option)\s*(?:is|:)*\s*\(?[A-E]\)?\W*$", "", text)
    found = [stated_answer(text)] if finish != "length" or re.search(r"answer is|answer\s*:", text, re.I) else []
    if finish != "length":
        for line in [x.strip() for x in text.splitlines() if x.strip()][-2:]:
            math = [next(g for g in m if g) for m in re.findall(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", line)]; whole = line.strip(" .$*"); found += [*math, whole, *(x.rsplit("=", 1)[-1].strip(" .$*") for x in (*math, whole) if "=" in x)]
            found += re.findall(r"-?\s?\d[\d,]*(?:\.\d+)?(?:\s?/\s?\d+)?|\([^()]*,[^()]*\)", line)[-1:]
    def late(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, late)  # a line such as "9^{9^{9}}" can keep the algebra busy for ever
    try:
        for x in dict.fromkeys(re.sub(r"(?<=-)\s+(?=\d)", "", x) for x in found if x and len(x) <= max(60, 2 * len(gold))):
            signal.setitimer(signal.ITIMER_REAL, 3)
            try:
                if same(x, gold):
                    return 1
            except TimeoutError:
                pass
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.signal(signal.SIGALRM, old)
    return 0


def judge(a: argparse.Namespace) -> None:
    from src.eval_harness.native_adapter import build_llm
    from step1_teacher_eval_audit import stop_rules
    from vllm import SamplingParams

    D, out = load(Path(a.problems)), Path(a.out); ps, twin = D["problems"], a.what == "twin"; arms = {"twin": ["R"], "files": ["S", "P", "A"], "without": ["B"], "shots": ["F", "G"]}[a.what]; few = D["shots"] if a.what == "shots" else {}
    if all([there(out / f"judged_{k}.json.gz", ps) for k in arms]):
        return print("JUDGED BEFORE")
    files = {} if twin or few else {k: str(Path(a.dir) / f) for k, f in (WITHOUT if a.what == "without" else FILES).items()}
    e = build_llm(TWIN if twin else HOST, files, 1, llama=True, dtype=a.dtype, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs, max_model_len=CAP + (SHOT_ROOM if few else 2048), enable_prefix_caching=True, seed=0)

    def nll(arm: str | None) -> float:
        o = e.generate([{"prompt_token_ids": q["ids"]} for q in D["check"]], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0), lora_request=arm)
        return -float(np.mean([np.mean([x[t].logprob for x, t in zip(r.prompt_logprobs[q["p_len"]:], q["ids"][q["p_len"]:])]) for q, r in zip(D["check"], o)]))
    base = nll(None)
    for k in arms:
        arm = k if k in files else None; now = nll(arm); print(f"CHECK {k}: the Qwen model's answers cost {now:.3f} a token, {base:.3f} without a file", flush=True)
        if k in "SB" and now > 0.8 * base or k == "P" and abs(now - base) < 1e-3:
            raise SystemExit(f"{k}: the engine does not run this adapter")
        if not there(out / f"judged_{k}.json.gz", ps):
            r = e.generate([few.get(k, "") + p["prompt"] for p in ps], SamplingParams(temperature=0, max_tokens=CAP, **stop_rules("abel", "rl_llama_8b" if twin else "llama_8b")), lora_request=arm); assert all(o.prompt_token_ids[0] == 128000 != o.prompt_token_ids[1] for o in r); save(out / f"judged_{k}.json.gz", rows(ps, r))  # one start token, as in training
        s = [x["samples"][0] for x in load(out / f"judged_{k}.json.gz")]; print(f"JUDGED {k}: {100 * np.mean([x['right'] for x in s]):.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True)
    print("JUDGEEND", flush=True)


def check(a: argparse.Namespace) -> None:
    """The training code's cost of the same answers, plain and with each file, beside what the engine printed."""
    import torch
    from src.compiler.offline_compiler import load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters

    seen = dict(re.findall(r"CHECK ([ASP]): the Qwen model's answers cost ([\d.]+)", Path(a.log).read_text())); m = load_text_causal_lm(HOST, device="cuda", dtype=getattr(torch, a.dtype), attn_implementation="sdpa").eval(); ads = attach_rank_adapters(m, rank=1); bad = []
    for k in "ASP":
        if k in FILES:
            load_rank_adapters(ads, str(Path(a.dir) / FILES[k]))
        cost = []
        for q in load(Path(a.problems))["check"]:
            with torch.no_grad():
                x = torch.tensor([q["ids"]], device="cuda"); lp = m(x).logits[0, q["p_len"] - 1:-1].float().log_softmax(-1); cost.append(-float(lp.gather(1, x[0, q["p_len"]:, None]).mean()))
        now = float(np.mean(cost)); print(f"TRAINER {k}: {now:.3f}, the engine said {seen[k]}", flush=True); bad += [k] if abs(now - float(seen[k])) > 0.02 else []
    save(Path(a.out) / "check.json", {"bad": bad})
    if bad:
        raise SystemExit(f"{bad}: the engine does not run the trained file")


def verdict(a: argparse.Namespace) -> dict:
    """Both markings. A statement counts only if it holds under both."""
    gold = {p["id"]: p["gold"] for p in load(Path(a.problems))["problems"]}; both = {"as written in the rule": decide(a, lambda x, i: x["right"]), "kinder to answers without a box": decide(a, lambda x, i: kinder(x["text"], gold[i], x["finish"]))}; one, two = both.values()
    res = both | {"holds under both": {k: one[k] if one[k] == two[k] else [x for x in one[k] if x in two[k]] or "not shown" if isinstance(one[k], list) and isinstance(two[k], list) else "not shown" for k in one if k[0] in "12345"}}
    print(json.dumps(res, indent=1)); return res


def decide(a: argparse.Namespace, mark) -> dict:
    v, cut, box, ids = {}, {}, {}, None; arms = "ASPR" + "".join(k for k in "BFG" if (Path(a.out) / f"judged_{k}.json.gz").exists()); page = {"F", "G"} <= set(arms)
    for k in arms:
        r = load(Path(a.out) / f"judged_{k}.json.gz"); now = [x["id"] for x in r]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids); s = [x["samples"][0] for x in r]
        v[k], cut[k], box[k] = 100 * np.array([float(mark(x, i)) for x, i in zip(s, ids)]), round(100 * float(np.mean([x["finish"] == "length" for x in s])), 1), round(100 * float(np.mean([bool(re.search(r"\\boxed", x["text"])) for x in s])), 1)
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); exact = lambda x: np.quantile(x[draw].mean(1), (0.0125, 0.9875)); q = lambda x: exact(x).round(1).tolist(); low = lambda k: exact(v[k[0]] - v[k[-1]])[0]  # noqa: E731
    d = {f"{x} - {y}": {"points": round(float((v[x] - v[y]).mean()), 2), "ci": q(v[x] - v[y])} for x, y in ("RA", "SA", "PA", "SR", "PR", "PS", *(("BA", "SB", "BR") if "B" in arms else ()), *(("FA", "GA", "SF", "SG", "PF", "PG", "RF", "RG") if page else ()))}; ok = lambda k, need: float((v[k[0]] - v[k[-1]]).mean()) >= need and low(k) > 0  # noqa: E731
    rl = ok("R - A", 5); works = {k: rl and ok(f"{k} - A", 5) for k in "SP"}
    res = {"problems": len(ids), "right": {k: {"judged": round(float(x.mean()), 1), "ci": q(x), "cut off": cut[k], "with a box": box[k]} for k, x in v.items()}, "minus": d, "1. normal RL helps here": "yes" if rl else "no yardstick",
           "2. a file carries across families": [k for k in works if works[k]] or "not shown", "3. as good as normal RL": [k for k in works if rl and works[k] and low(f"{k} - R") > -3] or "not shown", "4. our method is what does it": "yes" if works["P"] and ok("P - S", 3) else "not shown"}
    if page:
        res["5. more than a page of examples"] = [k for k in works if works[k] and all(ok(f"{k} - {x}", 5) for x in "FG")] or "not shown"
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("rounds"); p.add_argument("out")
    p = sub.add_parser("shots"); p.set_defaults(run=shots); p.add_argument("problems"); p.add_argument("out")
    p = sub.add_parser("judge"); p.set_defaults(run=judge); p.add_argument("problems"); p.add_argument("out"); p.add_argument("what", choices=("files", "twin", "without", "shots")); p.add_argument("--dir"); p.add_argument("--dtype", default="bfloat16"); p.add_argument("--memory", type=float, default=0.93); p.add_argument("--max-seqs", type=int, default=64)
    p = sub.add_parser("check"); p.set_defaults(run=check); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--dir"); p.add_argument("--dtype", default="bfloat16"); p.add_argument("--log", default="/content/vt/out/log/llama")
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("problems"); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
