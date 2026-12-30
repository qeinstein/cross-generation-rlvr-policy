"""Does a tiny hint get a stuck model unstuck? (PREREGISTERED_UNSTICK.md)

  python scripts/unstick.py source P.json VOTES OUT      # GPU, vLLM: the RL model answers the host's 0-of-8 problems and writes clues
  python scripts/unstick.py host P.json VOTES OUT        # GPU, vLLM: the host writes its own clues, then tries every problem under every arm
  python scripts/unstick.py verdict OUT                  # anywhere

VOTES is the folder of the plain host from scripts/votes.py (votes_*.json.gz). Every finished file is kept and skipped on a second call.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from votes import FIT, load, part, read, save, vote_files  # noqa: E402

SOURCE, HOST = "hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo", "Qwen/Qwen3-1.7B-Base"
CAP, TRIES, OF, N_SOURCE, N_CLUES, TOP, SEED = 2048, 16, 8, 16, 8, 4, 7  # 16 tries, scored as "at least one right in 8"
ARMS = ("none", "numbers", "clue", "own clue", "other numbers", "other clue", "solution")
ASK = "Please reason step by step, and put your final answer within \\boxed{}."
TRIVIAL = {"0", "1", "2", "3", "-1", "-2", "10", "100"}
RESULT = re.compile(r"=\s*\$?\s*(-?\\[dt]?frac\{-?\d+\}\{-?\d+\}|-?\d*\\sqrt\{\d+\}|-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?)(?![\d.,]*[A-Za-z\\^({])")
ANYWHERE = re.compile(r"(?<![\w.,\\{^_/])(-?\\[dt]?frac\{-?\d+\}\{-?\d+\}|-?\d*\\sqrt\{\d+\}|-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?)(?![\d.,]*[A-Za-z\\^({])")
# The same three examples for both writers; the RL model also sees a solution.
SHOTS = (("A rectangle has perimeter 30 and its length is twice its width. What is its area?", "50", "Let the width be $w$, so the length is $2w$. The perimeter is $2(w+2w)=6w=30$, so $w=5$. The area is $5 \\cdot 10 = 50$.", "Call the width w and write the perimeter using only w."),
         ("How many positive integers less than 100 are multiples of 4 or 6?", "32", "There are $24$ multiples of 4 and $16$ multiples of 6. Multiples of 12 are counted twice and there are $8$ of them. So $24+16-8=32$.", "Count each kind separately, then take away the numbers that are multiples of both, which are the multiples of 12."),
         ("What is the remainder when $7^{50}$ is divided by $5$?", "4", "Since $7 \\equiv 2$, look at powers of 2 modulo 5: $2, 4, 3, 1$. They repeat every 4. As $50 = 4 \\cdot 12 + 2$, the remainder is $4$.", "Replace 7 by its remainder modulo 5 and look for how often the powers repeat."))


def stuck(P: list[dict], votes: Path) -> list[dict]:
    """Fit problems on which the plain host was right in none of its 8 answers."""
    rows = [r for f, ps in vote_files(P).items() for r in load(votes / f)["rows"]]
    fit = part(P, FIT); assert [r["id"] for r in rows] == [p["id"] for p in fit]
    return [p for p, r in zip(fit, rows) if p["gold"] and not any(s["right"] for s in r["samples"])]


def bare(p: dict) -> str:
    """The problem without the chat frame."""
    a, b = p["prompt"].index("<|im_start|>user\n") + 17, p["prompt"].index("\n" + ASK); return p["prompt"][a:b]


def flat(t: str) -> str:
    """The text without anything that only changes how a result looks: spaces, dollar signs, units, degree signs, thousands commas."""
    t = t.replace("dfrac", "frac").replace("tfrac", "frac").replace("{,}", ",").replace("\u2212", "-").replace("\u03c0", "\\pi")
    t = re.sub(r"\\(?:text|textnormal|mbox|mathrm)\{[^}]*\}|\\(?:left|right|[,;!%$])|\^\{?\\circ\}?|[\s$%\u00b0]", "", t)
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", t))


def tells(text: str, gold: str) -> bool:
    """Does the text hold the final answer? Numbers only as whole numbers."""
    g, t = flat(gold), flat(text); return bool(re.search(rf"(?<![\d.]){re.escape(g)}(?![\d]|\.\d)", t)) if re.search(r"\d", g) else g.lower() in t.lower()


def near(x: str, gold: str) -> bool:
    """A decimal less than 1 away from a whole-number answer gives it away (183.2558 for 184)."""
    try:
        return "." in x and gold.strip().lstrip("-").isdigit() and abs(float(x) - int(gold)) < 1
    except ValueError:
        return False


def numbers(answer: str, p: dict) -> list[str]:
    """Up to TOP in-between results of an answer, in order: what stands right after '=' before the box; with fewer than two of those, every number before the box.
    Never a number of the problem, a trivial one, the final answer or a part of it."""
    from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

    text = re.sub(r"(?m)^[\s#*]*(?:Step\s+|Case\s+)?\d+[.:)]", "", answer[:answer.rfind("\\boxed")])  # "4." and "Step 5:" are not results
    for rule in (RESULT, ANYWHERE):
        out = []
        for m in rule.finditer(text):
            x = m[1].replace(",", "")
            if x not in out and x not in TRIVIAL and not tells(bare(p), x) and not tells(p["gold"], x) and not tells(x, p["gold"]) and not near(x, p["gold"]) and not same(x, p["gold"]):
                out.append(x)
        if len(out) > 1:
            break
    return [out[i] for i in sorted({round(k) for k in np.linspace(0, len(out) - 1, min(TOP, len(out)))})] if out else []


def clue_prompt(p: dict, solution: str | None) -> str:
    """Plain text with three worked examples, so that a base model can follow it too."""
    one = lambda q, a, s, c: f"Problem: {q}\n" + (f"Solution: {s}\n" if solution else f"Final answer: {a}\n") + f"Hint for a student who is stuck (one sentence, without the final answer): {c}"  # noqa: E731
    return "\n\n".join([*(one(*s) for s in SHOTS), one(bare(p), p["gold"], solution, "").rstrip()])


def first_clue(outs: list, gold: str) -> str | None:
    """The first finished clue of 4 to 40 words that does not hold the answer in any form."""
    from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

    for t in (o.text for o in outs if o.finish_reason != "length"):
        c = t.strip().split("\n")[0].strip()
        if 4 <= len(c.split()) <= 40 and "boxed" not in c and not tells(c, gold) and not any(same(m[1].replace(",", ""), gold) for m in ANYWHERE.finditer(c)):
            return c
    return None


def hinted(p: dict, kind: str, hint) -> str:
    say = {"numbers": lambda h: "Hint: a correct solution passes through these results, in this order: " + ", ".join(f"${x}$" for x in h) + ".", "clue": lambda h: f"Hint: {h}", "solution": lambda h: f"Here is a correct solution:\n{h}\nNow solve the problem yourself."}[kind](hint)
    assert p["prompt"].count("\n" + ASK) == 1; return p["prompt"].replace("\n" + ASK, f"\n{say}\n{ASK}")


# ---------------------------------------------------------------- GPU
def engine(repo: str, a: argparse.Namespace):
    from vllm import LLM

    return LLM(model=repo, dtype=a.dtype, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs, max_model_len=CAP + 3072, enable_prefix_caching=True, seed=0)


def ask(e, prompts: list[str], n: int, cap: int, seed: int, stop: dict) -> list[list]:
    from vllm import SamplingParams

    t0 = time.time(); outs = e.generate(prompts, SamplingParams(n=n, temperature=0.7, top_p=0.95, max_tokens=cap, seed=seed, **stop)); assert len(outs) == len(prompts) and all(len(o.outputs) == n for o in outs)
    k = sum(len(c.token_ids) for o in outs for c in o.outputs); print(f"{len(prompts)} prompts, {k} tokens, {time.time() - t0:.0f}s", flush=True); return [o.outputs for o in outs]


def graded(outs: list, gold: str) -> list[dict]:
    from analyze_v2 import grade

    return [{"text": c.text, "finish": c.finish_reason, "right": bool(grade(c.text, gold, "simplerl"))} for c in outs]


def middle(s: list[dict]) -> str | None:
    """Of the finished right answers with a box the one of middle length: the shortest are often lucky guesses."""
    good = sorted((x["text"] for x in s if x["right"] and x["finish"] == "stop" and "\\boxed" in x["text"]), key=len); return good[len(good) // 2] if good else None


def source(a: argparse.Namespace) -> None:
    from step1_teacher_eval_audit import stop_rules

    out, ps = Path(a.out), stuck(read(a.problems), Path(a.votes))
    if (out / "source.json.gz").exists():
        return print("SOURCE BEFORE")
    e = engine(a.source, a); got = ask(e, [p["prompt"] for p in ps], N_SOURCE, CAP, SEED, stop_rules("simplerl", "teacher_7b")); rows = []
    for p, o in zip(ps, got):
        s = graded(o, p["gold"]); rows.append({"id": p["id"], "n": p["n"], "gold": p["gold"], "right of 16": sum(x["right"] for x in s), "solution": middle(s)})
    use = [(p, r) for p, r in zip(ps, rows) if r["solution"]]; clues = ask(e, [clue_prompt(p, r["solution"][:6000]) for p, r in use], N_CLUES, 80, SEED, {"stop": ["\n"]})
    for (p, r), c in zip(use, clues):
        r["clue"], r["numbers"] = first_clue(c, p["gold"]), numbers(r["solution"], p)
    save(out / "source.json.gz", rows); print("SOURCEEND", len(rows), "stuck,", len(use), "solved by the source,", sum(bool(r["clue"]) for _, r in use), "with a clue,", sum(bool(r["numbers"]) for _, r in use), "with numbers", flush=True)


def host(a: argparse.Namespace) -> None:
    from step1_teacher_eval_audit import stop_rules

    out, P = Path(a.out), {p["id"]: p for p in read(a.problems)}; rows = [r for r in load(out / "source.json.gz") if r["solution"]]; ps = [P[r["id"]] for r in rows]
    if (out / "tries.json.gz").exists():
        return print("HOST BEFORE")
    e, stop = engine(a.host, a), stop_rules("simplerl", "student_1.7b")  # the host's own clue as in NuRL: it sees the answer, explains it, and takes the clue from its explanation
    told = [middle(graded(o, p["gold"])) for p, o in zip(ps, ask(e, [p["prompt"].replace("\n" + ASK, f"\nThe final answer is ${p['gold']}$. Explain step by step why.\n{ASK}") for p in ps], N_CLUES, CAP, SEED, stop))]
    own = [first_clue(c, p["gold"]) for p, c in zip(ps, ask(e, [clue_prompt(p, t and t[:6000]) for p, t in zip(ps, told)], N_CLUES, 80, SEED, {"stop": ["\n"]}))]
    def of_another(k: str) -> list:  # the next problem's hint of the same kind
        have = [i for i, r in enumerate(rows) if r[k]]; nxt = {i: rows[have[(j + 1) % len(have)]][k] for j, i in enumerate(have)}; return [nxt.get(i) for i in range(len(rows))]
    hints = {"numbers": [r["numbers"] or None for r in rows], "clue": [r["clue"] for r in rows], "own clue": own, "other numbers": of_another("numbers"), "other clue": of_another("clue"), "solution": [r["solution"][:6000] for r in rows]}
    kind, jobs = {"numbers": "numbers", "other numbers": "numbers", "clue": "clue", "own clue": "clue", "other clue": "clue", "solution": "solution"}, [(i, "none", p["prompt"]) for i, p in enumerate(ps)]
    jobs += [(i, arm, hinted(ps[i], kind[arm], h)) for arm, hs in hints.items() for i, h in enumerate(hs) if h]
    random.Random(0).shuffle(jobs); got = ask(e, [j[2] for j in jobs], TRIES, CAP, SEED + 1, stop); res = {(i, arm): graded(o, ps[i]["gold"]) for (i, arm, _), o in zip(jobs, got)}
    save(out / "tries.json.gz", [{"id": p["id"], "n": p["n"], "problem": bare(p), "gold": p["gold"], "right of 16": rows[i]["right of 16"], "own explanation": told[i], "hints": {k: v[i] for k, v in hints.items()}, "tries": {arm: res[i, arm] for arm in ARMS if (i, arm) in res}} for i, p in enumerate(ps)]); print("HOSTEND", len(ps), flush=True)


GIVEN_AWAY = {"numbers": {268, 724}, "clue": {443}}  # hints that still hold the answer, found by reading all of them before the results (PREREGISTERED_UNSTICK.md)


def last_sum(r: dict) -> bool:
    """Is the answer one operation on two of the shown numbers?"""
    def val(x: str) -> float | None:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", flat(x)); t = f"{m[1]}{m[2]}/{m[3]}" if m else flat(x)
        try:
            a, *b = t.split("/"); return float(a) / float(b[0]) if b else float(a)
        except (ValueError, ZeroDivisionError):
            return None
    v, g = [x for x in map(val, r["hints"]["numbers"] or []) if x is not None], val(r["gold"])
    return g is not None and any(abs(z - g) < 1e-6 * max(1, abs(g)) for i, x in enumerate(v) for y in v[:i] + v[i + 1:] for z in (x + y, x - y, x * y, *([x / y] if y else [])))


def verdict(a: argparse.Namespace) -> dict:
    rows = load(Path(a.out) / "tries.json.gz")
    for r in rows:
        for arm, bad in GIVEN_AWAY.items():
            r["n"] in bad and r["tries"].pop(arm, None)
    hits = {arm: np.array([[t["right"] for t in r["tries"].get(arm, r["tries"]["none"])] for r in rows], float) for arm in ARMS}  # without a hint: the answers under "none"
    once = lambda v: 100 * np.array([1 - math.comb(len(t) - int(t.sum()), OF) / math.comb(len(t), OF) for t in v])  # noqa: E731  chance that 8 of the tries hold a right one
    any_, rate = {k: once(v) for k, v in hits.items()}, {k: 100 * v.mean(1) for k, v in hits.items()}; every = np.ones(len(rows), bool)
    def diff(x: str, y: str, d: dict = any_, use: np.ndarray = every, lo: float = 0.0125) -> dict:
        v = (d[x] - d[y])[use]; draw = np.random.default_rng(0).integers(len(v), size=(20000, len(v))); return {"points": round(float(v.mean()), 1), "ci": np.quantile(v[draw].mean(1), (lo, 1 - lo)).round(1).tolist(), "n": len(v)} if len(v) else {"n": 0}
    ok = lambda d, need: d["points"] >= need and d["ci"][0] > 0  # noqa: E731
    pairs = {f"{x} - {y}": diff(x, y) for x in ("numbers", "clue") for y in ("none", f"other {x}", "own clue")} | {"own clue - none": diff("own clue", "none"), "solution - none": diff("solution", "none")}
    first = {x: ok(pairs[f"{x} - none"], 15) and ok(pairs[f"{x} - other {x}"], 10) for x in ("numbers", "clue")}; both = {x: first[x] and ok(pairs[f"{x} - own clue"], 10) for x in first}
    sure, sums, two = np.array([r["right of 16"] >= 4 for r in rows]), np.array([last_sum(r) for r in rows]), np.array([all(k in r["tries"] for k in ("clue", "own clue")) for r in rows])
    side = {"the 7B is right at least 4 times in 16": {k: diff(*k.split(" - "), any_, sure) for k in pairs}, "numbers - none, without problems whose numbers leave one last sum": diff("numbers", "none", any_, ~sums), "clue - own clue, where both exist": diff("clue", "own clue", any_, two)}
    stop = {x: "stop" if pairs[f"{x} - none"]["ci"][1] < 15 else "not shown" for x, v in first.items() if not v}
    res = {"problems": len(rows), "hints there": {k: sum(k in r["tries"] for r in rows) for k in ARMS}, "solved at least once in 8": {k: round(float(v.mean()), 1) for k, v in any_.items()}, "right answers": {k: round(float(v.mean()), 1) for k, v in rate.items()},
           "differences, solved at least once": pairs, "differences, right answers": {k: diff(*k.split(" - "), rate) for k in pairs}, "1. a carried hint works": [k for k, v in first.items() if v] or "no", "2. carrying it beats a hint the host writes itself": [k for k, v in both.items() if v] or "no", "where 1 fails": stop, "beside it": side}
    print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    for name, f in (("source", source), ("host", host)):
        p = sub.add_parser(name); p.set_defaults(run=f); [p.add_argument(k) for k in ("problems", "votes", "out")]; p.add_argument("--source", default=SOURCE); p.add_argument("--host", default=HOST)
        p.add_argument("--dtype", default="float16"); p.add_argument("--memory", type=float, default=0.9); p.add_argument("--max-seqs", type=int, default=128)
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
