"""Send the workout (PREREGISTERED_PRACTICE.md): a small file of exercises with their final results; any model does its own short RL with it and ends up with its own small adapter.

  python scripts/practice.py pack MIX_LIST.json PACK.json.gz                          # laptop: 1,024 easy and 1,024 hard exercises
  python scripts/practice.py run PACK.json.gz OUT --lr 3e-4 [--steps 100]             # one GPU: engine and trainer side by side
  python scripts/practice.py exam OUT GSM.json MATH.json --adapters FOLDER --arms A R K   # K: FOLDER/K.pt
  python scripts/practice.py verdict OUT MATH.json [--hand MARKS.json]                # anywhere

Each step: the model tries 64 exercises 8 times, every try is marked right or wrong, and one policy-gradient step on a rank-1 adapter makes the tries that did better than
their siblings more likely. The model never sees a result, and no text of another model is used anywhere."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from votes import load, save, there  # noqa: E402

HOST, TWIN = "Qwen/Qwen2.5-1.5B", "hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo"
FAMILY = {HOST: ("qwen2", [151645, 151643]), TWIN: ("qwen2", [151645, 151643]), "HuggingFaceTB/SmolLM2-1.7B": ("llama", [0]), "tiiuae/Falcon3-1B-Base": ("llama", [11])}  # layer names in the engine, end tokens
SEED, CAP, TRY_CAP, ENDS, WEIGHT = 42, 2048, 1024, [151645, 151643], 0.125  # ENDS: the end tokens of the host (engine_of sets them; both of Qwen's); WEIGHT: size of one token's loss in half precision, taken out again before the step


def rules() -> dict:
    from step1_teacher_eval_audit import ABEL_STOPS

    return {"stop": ABEL_STOPS, "stop_token_ids": ENDS}


def pack(a: argparse.Namespace) -> None:
    from compile_v2 import calibration_problems

    D, hard = load(Path(a.list)), calibration_problems(SEED, 1024)
    easy = [{"q": p["problem"], "a": p["gold"]} for p in D["ask"] if p["kind"] == "easy"][:1024]; hard = [{"q": p["problem"], "a": D["known"][p["id"]]} for p in hard if D["known"][p["id"]]]
    save(Path(a.out), {"easy": easy, "hard": hard}); print(len(easy), "easy,", len(hard), "hard,", Path(a.out).stat().st_size, "bytes")


# ---------------------------------------------------------------- the parts that need no GPU
def draw(P: dict, step: int, n: int) -> list[dict]:
    """The exercises of one step, half easy and half hard: every exercise once before any comes again, in a new order each round."""
    out = []
    for kind in ("easy", "hard"):
        have, half = P[kind], n // 2
        for k in range(step * half, (step + 1) * half):
            out.append({**have[order(kind, k // len(have), len(have))[k % len(have)]], "kind": kind})
    return out


@lru_cache(8)
def order(kind: str, turn: int, n: int) -> list[int]:
    out = list(range(n)); random.Random(f"{SEED} {kind} {turn}").shuffle(out); return out


def in_time(f, *x, seconds: float = 3) -> int:
    """f(*x), or 0 if it takes too long: a result such as 9^{9^{9}} can keep the algebra busy for ever."""
    def late(*_):
        raise TimeoutError
    old = signal.signal(signal.SIGALRM, late); signal.setitimer(signal.ITIMER_REAL, seconds, 0.5)  # rings again if the algebra swallows the first one
    try:
        return int(bool(f(*x)))
    except TimeoutError:
        return 0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0); signal.signal(signal.SIGALRM, old)


def mark(x: tuple[str, str, str]) -> int:
    from analyze_v2 import grade

    text, gold, finish = x
    return in_time(grade, text, gold, "abel") if finish == "stop" else 0


def worth(right: np.ndarray) -> np.ndarray:
    """(exercises, tries) of 0/1 -> each try against the average of its siblings; an exercise with all right or all wrong teaches nothing."""
    n = right.shape[1]; return right - (right.sum(1, keepdims=True) - right) / (n - 1)


def batches(lengths: list[int], room: int) -> list[list[int]]:
    """Answers of like length together, at most `room` tokens with padding (one answer always fits)."""
    out: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if out and (len(out[-1]) + 1) * lengths[i] <= room:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def gradient(model, seqs: list[dict], room: int, dev: str) -> tuple[float, float]:
    """Adds the policy gradient of all answers to the adapter (times WEIGHT). Returns the mean difference between the trainer's and the engine's log-probs, and the share of answers used for it."""
    import torch
    from src.compiler.offline_compiler import forward_selected_chosen_logprobs

    off, seen = 0.0, 0
    for b in batches([len(s["ids"]) for s in seqs], room):
        long = max(len(seqs[i]["ids"]) for i in b); inp = torch.full((len(b), long), ENDS[-1], device=dev); row, pos, tgt, w, eng = [], [], [], [], []
        for j, i in enumerate(b):  # padded on the right, so nothing real ever looks at padding
            s = seqs[i]; ids = torch.tensor(s["ids"], device=dev); inp[j, : len(ids)] = ids; p = torch.arange(s["p_len"] - 1, len(ids) - 1, device=dev)
            row.append(torch.full_like(p, j)); pos.append(p); tgt.append(ids[p + 1]); w.append(torch.full((len(p),), s["worth"], device=dev)); eng += s["logp"]
        lp = forward_selected_chosen_logprobs(model, inp, None, torch.cat(row), torch.cat(pos), torch.cat(tgt)).float()
        (-(torch.cat(w) * lp).sum() * WEIGHT).backward()
        off += float((lp.detach().cpu() - torch.tensor(eng)).abs().sum()); seen += len(eng)
    return off / max(seen, 1), seen


def practice(engine, model, ads: dict, P: dict, out: Path, a: argparse.Namespace, dev: str, marker=None) -> list[dict]:
    """The loop. `engine(prompts, tries, seed, adapter_file)` gives, for each prompt, (prompt token ids, [{ids, text, finish, logp}])."""
    import torch
    from src.compiler.rank_adapter import save_rank_adapters
    from step1_teacher_eval_audit import build_prompt

    out.mkdir(parents=True, exist_ok=True); params = [p for m in ads.values() for p in (m.lora_A, m.lora_B)]; opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.95)); log, first, bad = [], 0, 0; now = out / "now.pt"
    settings = {k: getattr(a, k) for k in ("lr", "steps", "exercises", "tries", "host", "dtype")}
    if (out / "state.pt").exists():  # go on after a stop
        S = torch.load(out / "state.pt", map_location=dev, weights_only=True); assert json.loads(S["settings"]) == settings, "started with other settings"; opt.load_state_dict(S["opt"]); first = S["step"]; log = load(out / "log.json")[:first]
        with torch.no_grad():
            for p, q in zip(params, S["numbers"], strict=True):
                p.copy_(q)
        save_rank_adapters(ads, now)  # the file may be one step ahead
    else:
        save_rank_adapters(ads, now)
    for step in range(first, a.steps):
        t0 = time.time(); todo = draw(P, step, a.exercises); answers = engine([build_prompt(p["q"], "abel") for p in todo], a.tries, SEED + step, str(now)); t1 = time.time()
        jobs = [(s["text"], p["a"], s["finish"]) for p, (_, ss) in zip(todo, answers, strict=True) for s in ss]; right = np.array(list(marker(jobs) if marker else map(mark, jobs)), float).reshape(len(todo), a.tries); v = worth(right); t2 = time.time()
        seqs = [{"ids": [*pid, *s["ids"]], "p_len": len(pid), "logp": s["logp"], "worth": float(v[i, j])} for i, (pid, ss) in enumerate(answers) for j, s in enumerate(ss) if v[i, j] and s["ids"]]
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / 5)  # five steps to warm up
        gap = tokens = size = 0.0; opt.zero_grad(set_to_none=True)
        if seqs:
            gap, tokens = gradient(model, seqs, a.room, dev)
            if gap > a.tolerance:
                raise SystemExit(f"step {step + 1}: engine and trainer do not run the same model, their log-probs differ by {gap:.3f}")
            scale = WEIGHT * sum(len(s["logp"]) for s in seqs)
            for p in params:
                if p.grad is not None:
                    p.grad /= scale
            size = math.sqrt(sum(float(p.grad.square().sum()) for p in params if p.grad is not None))
            if math.isfinite(size):
                opt.step(); bad = 0
            else:
                bad += 1
                if bad >= 5:
                    raise SystemExit("five steps in a row without a finite gradient")
        every = [s for _, ss in answers for s in ss]; n = len(todo) // 2
        log.append({"step": step + 1, "right": round(100 * right.mean(), 2), "easy": round(100 * right[:n].mean(), 2), "hard": round(100 * right[n:].mean(), 2), "tokens": round(float(np.mean([len(s["ids"]) for s in every])), 1), "cut off": round(100 * float(np.mean([s["finish"] == "length" for s in every])), 1),
                    "used": len(seqs), "gradient": size, "engine against trainer": round(gap, 4), "seconds": [round(x) for x in (t1 - t0, t2 - t1, time.time() - t2)], "each": right.sum(1).astype(int).tolist()})  # each: right tries of every exercise, in the order of draw()
        if (step + 1) % 25 == 0:
            save_rank_adapters(ads, out / f"step{step + 1}.pt")
        save_rank_adapters(ads, now); save(out / "log.json", log); tmp = out / "state.tmp"  # the state goes last, in one piece: whatever is cut off before it is done again from the old state
        torch.save({"numbers": [p.detach().cpu() for p in params], "opt": opt.state_dict(), "step": step + 1, "settings": json.dumps(settings)}, tmp); os.replace(tmp, out / "state.pt")
        print("STEP", json.dumps(log[-1]), flush=True)
    return log


# ---------------------------------------------------------------- with the real engine
def engine_of(a: argparse.Namespace, repo: str, files: dict[str, str], memory: float):
    global ENDS
    from src.eval_harness.native_adapter import build_llm

    kind, ENDS = FAMILY[repo]; return build_llm(repo, files, 1, **{kind: True}, dtype=a.dtype, gpu_memory_utilization=memory, max_num_seqs=a.max_seqs, max_model_len=CAP + 1024, enable_prefix_caching=True, seed=0)


def run(a: argparse.Namespace) -> None:
    import torch
    from src.compiler.offline_compiler import load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters
    from vllm import SamplingParams

    out = Path(a.out); P = load(Path(a.pack))
    if a.trial:
        P = {k: v[:a.trial] for k, v in P.items()}
    e = engine_of(a, a.host, {"now": str(out / "now.pt")}, a.memory)

    def engine(prompts, tries, seed, file):
        e.active = None if e.active is None else "old"; assert e.paths["now"] == file  # the file has changed: load it again
        outs = e.generate(prompts, SamplingParams(n=tries, temperature=1.0, max_tokens=TRY_CAP, logprobs=0, **rules()), lora_request="now")  # no seed for each answer: it can halve the speed
        return [(list(o.prompt_token_ids), [{"ids": list(c.token_ids), "text": c.text, "finish": c.finish_reason, "logp": [x[t].logprob for x, t in zip(c.logprobs, c.token_ids, strict=True)]} for c in o.outputs]) for o in outs]
    torch.manual_seed(SEED); model = load_text_causal_lm(a.host, device="cuda", dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad = False
    ads = attach_rank_adapters(model, rank=1); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.config.use_cache = False; model.train()
    with torch.enable_grad(), ProcessPoolExecutor(3, mp_context=get_context("spawn")) as ex:
        practice(engine, model, ads, P, out, a, "cuda", lambda jobs: ex.map(mark, jobs, chunksize=16))
    print("PRACTICEEND", flush=True)


def exam(a: argparse.Namespace) -> None:
    from analyze_v2 import grade
    from other_family import number_right
    from vllm import SamplingParams

    out = Path(a.out); sets = {("gsm" if load(Path(f))["problems"][0]["id"].startswith("gsm8k") else "math"): load(Path(f))["problems"][: a.trial or None] for f in a.problems}; ways = {"greedy": {"temperature": 0}, "makers": {"temperature": 1.0, "top_p": 0.95}}
    if "R" in a.arms and len(a.arms) > 1:  # a finished engine does not give its memory back: one process for each model
        for part in (["R"], [k for k in a.arms if k != "R"]):
            i = sys.argv.index("--arms"); subprocess.run([sys.executable, "-u", *sys.argv[:i], "--arms", *part, *sys.argv[i + 1 + len(a.arms):]], check=True)
        return
    for repo, arms in ((a.twin, [k for k in a.arms if k == "R"]), (a.host, [k for k in a.arms if k != "R"])):
        files = {k: str(Path(a.adapters) / f"{k}.pt") for k in arms if k not in "AR"}; todo = sorted(((w, s, k) for w in ways for s in sets for k in arms if not there(out / f"{s}_{w}_{k}.json.gz", sets[s])), key=lambda x: x[2] not in "ARK")  # what decides comes first
        if not todo:
            continue
        e = engine_of(a, repo, files, 0.88)
        for w, s, k in todo:
            t0, ps = time.time(), sets[s]; outs = e.generate([p["prompt"] for p in ps], [SamplingParams(**ways[w], max_tokens=CAP, seed=p["n"], **rules()) for p in ps], lora_request=k if k in files else None); c = [o.outputs[0] for o in outs]
            save(out / f"{s}_{w}_{k}.json.gz", [{"id": p["id"], "n": p["n"], "samples": [{"text": x.text, "n_tokens": len(x.token_ids), "finish": x.finish_reason, "right": number_right(x.text, p["gold"], x.finish_reason) if s == "gsm" else in_time(grade, x.text, p["gold"], "abel")}]} for p, x in zip(ps, c, strict=True)])
            print("EXAM", s, w, k, "done in", round(time.time() - t0), "s, cut off", round(100 * float(np.mean([x.finish_reason == "length" for x in c])), 1), flush=True)
    print("EXAMEND", flush=True)


def verdict(a: argparse.Namespace) -> dict:
    """`folder` holds the exams of A, R and the taken learning rate (its adapter was called K). MATH is read with both markings, GSM8K with its own.
    --hand: marks by hand from practice_hand.py, {"set way arm": {problem id: 0 or 1}} for 150 random problems of K and R and {"set way arm cut": ...} for all their cut-off answers; they correct K - R, as in PREREGISTERED_MIX.md."""
    from other_family import kinder

    f = Path(a.folder); gold = {p["id"]: p["gold"] for p in load(Path(a.math))["problems"]}; hand = load(Path(a.hand)) if a.hand else {}; rng = lambda: np.random.default_rng(0); res: dict = {}  # noqa: E731
    say = lambda x: [round(float(x.mean()), 2), *np.quantile(x[rng().integers(len(x), size=(10000, len(x)))].mean(1), (0.0125, 0.9875)).round(2).tolist()]  # noqa: E731
    for s in ("gsm", "math"):
        for w in ("greedy", "makers"):
            r = {k: load(f / f"{s}_{w}_{k}.json.gz") for k in "ARK" if k != "R" or not a.no_twin}; ids = [x["id"] for x in r["A"]]; assert all([x["id"] for x in y] == ids for y in r.values()) and len(set(ids)) == len(ids)
            marks = {"own": lambda x: x["samples"][0]["right"]} | ({"kinder": lambda x: kinder(x["samples"][0]["text"], gold[x["id"]], x["samples"][0]["finish"])} if s == "math" else {}); one: dict = {}
            for name, m in marks.items():
                v = {k: 100 * np.array([float(m(x)) for x in y]) for k, y in r.items()}; d = {f"{x} - {y}": say(v[x] - v[y]) for x, y in ("KA", "KR", "RA") if {x, y} <= set(v)}; one[name] = {"right": {k: round(float(x.mean()), 1) for k, x in v.items()}, **d}
            up = lambda d: d[0] >= 5 and d[1] > 0  # noqa: E731
            saved = lambda x: m(x) or x["samples"][0]["finish"] == "length"; one["K - A if every cut-off answer of A were right"] = say(100 * np.array([float(m(x)) - float(saved(y)) for x, y in zip(r["K"], r["A"], strict=True)]))  # noqa: E731  how much is more than learning to stop
            h = {k: hand.get(f"{s} {w} {k}") for k in "KR"}
            if all(h.values()):  # v: the last marking, kinder for MATH. First every cut-off answer as marked by hand, then the mean of (hand minus automatic) on the 150, as in scripts/gsm_hand.py
                at = {i: n for n, i in enumerate(ids)}; fix = {k: v[k].copy() for k in "KR"}
                for k in "KR":
                    cut = hand[f"{s} {w} {k} cut"]; assert set(cut) == {x["id"] for x in r[k] if x["samples"][0]["finish"] == "length"}, "every cut-off answer needs a mark"
                    for i, m in cut.items():
                        fix[k][at[i]] = 100.0 * m
                both = sorted(h["K"]); assert both == sorted(h["R"]) and len(both) >= 150; err = np.array([(100 * h["K"][i] - fix["K"][at[i]]) - (100 * h["R"][i] - fix["R"][at[i]]) for i in both]); z = fix["K"] - fix["R"]; g = rng()
                many = z[g.integers(len(z), size=(10000, len(z)))].mean(1) + err[g.integers(len(err), size=(10000, len(err)))].mean(1); one["K - R corrected by hand"] = [round(float(z.mean() + err.mean()), 2), *np.quantile(many, (0.0125, 0.9875)).round(2).tolist()]
                one["by hand"] = {k: {"150 by hand": round(100 * float(np.mean(list(h[k].values()))), 1), "150 automatic": round(float(np.mean([v[k][at[i]] for i in both])), 1), "all, cut-off ones by hand": round(float(fix[k].mean()), 1)} for k in "KR"}
            c = one.get("K - R corrected by hand"); res[f"{s} {w}"] = one | {"cut off": {k: round(100 * float(np.mean([x["samples"][0]["finish"] == "length" for x in y])), 1) for k, y in r.items()}, "yardstick": not a.no_twin and all(up(one[m]["R - A"]) for m in marks), "practice works": all(up(one[m]["K - A"]) for m in marks),
                                                                          "as good as normal RL": "wait for the marks by hand" if c is None else bool(c[0] > -3 and c[2] >= 0)}
    ways = ("greedy", "makers"); every = lambda k: {w: [res[f"{s} {w}"][k] for s in ("gsm", "math")] for w in ways}; yard, works, good = every("yardstick"), every("practice works"), every("as good as normal RL")  # noqa: E731
    out = {**res, "normal RL helps here": {w: all(yard[w]) for w in ways}, "1. practice works": {w: all(works[w]) for w in ways},
           "2. as good as normal RL": {w: "no yardstick" if not all(yard[w]) else False if not all(works[w]) else "wait for the marks by hand" if any(isinstance(x, str) for x in good[w]) else all(good[w]) for w in ways}}
    print(json.dumps(out, indent=1)); return out


def choose(a: argparse.Namespace) -> str:
    """The learning rate with more right tries in the last ten steps, on the exercises; a tie goes to the smaller."""
    logs = {f: load(Path(f) / "log.json") for f in a.folders}; score = {f: float(np.mean([x["right"] for x in v[-10:]])) for f, v in logs.items()}; rate = {f: json.loads((Path(f) / "rate.json").read_text())["lr"] for f in logs}
    best = max(sorted(logs, key=lambda f: rate[f]), key=lambda f: score[f]); print(json.dumps({"right in the last ten steps": score, "taken": best})); return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("pack"); p.set_defaults(run=pack); p.add_argument("list"); p.add_argument("out")
    p = sub.add_parser("run"); p.set_defaults(run=run); p.add_argument("pack"); p.add_argument("out"); p.add_argument("--lr", type=float, required=True); p.add_argument("--steps", type=int, default=100); p.add_argument("--exercises", type=int, default=64); p.add_argument("--tries", type=int, default=8)
    p.add_argument("--memory", type=float, default=0.45); p.add_argument("--room", type=int, default=8192, help="tokens in one training pass, with padding"); p.add_argument("--tolerance", type=float, default=0.1)
    q = sub.add_parser("exam"); q.set_defaults(run=exam); q.add_argument("out"); q.add_argument("problems", nargs="+"); q.add_argument("--arms", nargs="+", required=True); q.add_argument("--adapters", default="."); q.add_argument("--twin", default=TWIN)
    for x in (p, q):
        x.add_argument("--host", default=HOST); x.add_argument("--dtype", default="float16"); x.add_argument("--max-seqs", type=int, default=128); x.add_argument("--trial", type=int, default=0)
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("folder"); p.add_argument("math", help="the MATH problem file, for the kinder marking"); p.add_argument("--hand"); p.add_argument("--no-twin", action="store_true", help="a host without a public RL version: only statement 1")
    p = sub.add_parser("choose"); p.set_defaults(run=choose); p.add_argument("folders", nargs="+")
    x = ap.parse_args(); x.run(x)
