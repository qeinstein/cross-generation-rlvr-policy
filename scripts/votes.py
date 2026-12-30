"""Does the RL change hold more than the model's own votes? (PREREGISTERED_VOTES.md)

  python scripts/votes.py problems OUT.json                          # laptop: fit, practice and judged problems (192-2175 of the usual order)
  python scripts/votes.py write P.json OUT --start none|FILE.pt      # GPU, vLLM: greedy answers of the start model, then 8 answers per fit problem
  python scripts/votes.py train P.json OUT --start none|FILE.pt      # GPU, torch: SFT and DPO on the votes of 128 and of 832 problems
  python scripts/votes.py judge P.json OUT --start none|FILE.pt      # GPU, vLLM: greedy answers with every trained adapter
  python scripts/votes.py verdict OUT_NONE OUT_C                     # anywhere
  train and judge take --key (answers are marked by the answer key, not by the votes) and --sizes full: PREREGISTERED_WORKOUT.md
  python scripts/votes.py workout OUT_NONE OUT_C OUT_KEY OUT_KEY2    # anywhere: the verdict of that test

One OUT folder per start: the plain host (arms A, b, B) and the shift adapter (arms C, d, D). Every finished file is kept and skipped on a second call.
True answers are used for the practice and judged scores and to report how good the votes are; training never sees them, except the fit problems' answers under --key.
"""
import argparse
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
REPO, FIT, SMALL, PICK, JUDGE = "Qwen/Qwen3-1.7B-Base", (192, 1024), int(os.environ.get("VOTES_SMALL", 128)), (1024, 1152), (1152, 2176)  # VOTES_SMALL is for trials
CAP, N_VOTES, T_VOTES, NEED, KEEP, SEED, BLOCK = 2048, 8, 0.7, 4, 2, 42, 176
TWICE = (2106, 2139)  # judged problems whose text (nearly) equals fit problems 421 and 365
SETTINGS = {"sft": {"lr": 1e-3, "epochs": 3}, "dpo": {"lr": 3e-4, "epochs": 3, "beta": 0.1}}
SIZES, RANK = ("small", "full"), 2  # the engine has room for the shift adapter and the one that learns beside it


def save(path: Path, x) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(x).encode()) if path.suffix == ".gz" else json.dumps(x, indent=1).encode()); os.replace(tmp, path)


def load(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def problems(a: argparse.Namespace) -> None:
    import compile_v2 as cv
    from datasets import load_dataset
    from src.eval_harness.verifiers import extract_boxed

    train = load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train"); out = []
    for n, p in enumerate(cv.calibration_problems(SEED, JUDGE[1])):
        if n >= FIT[0]:
            r = train[int(p["id"].split("_")[-1])]; assert r["problem"] == p["problem"]
            out.append({"n": n, "id": p["id"], "gold": extract_boxed(r["solution"]), "prompt": cv.audit.build_prompt(p["problem"], "simplerl")})
    assert len({p["id"] for p in out}) == JUDGE[1] - FIT[0]; out = [p for p in out if (p["gold"] or p["n"] < PICK[0])]  # number 1906 has no printed answer
    save(Path(a.out), out); print({k: sum(lo <= p["n"] < hi for p in out) for k, (lo, hi) in dict(fit=FIT, pick=PICK, judge=JUDGE).items()})


def read(file: str) -> list[dict]:
    return [p for p in load(Path(file)) if p["n"] not in TWICE]


def part(P: list[dict], span: tuple[int, int]) -> list[dict]:
    return [p for p in P if span[0] <= p["n"] < span[1]]


# ---------------------------------------------------------------- votes
def groups(boxes: list[str | None]) -> list[list[int]]:
    """Answers with the same final result, largest group first. Answers without a box belong to no group."""
    from src.eval_harness.math_grader_v2 import math_answers_match_v2 as same

    out: list[list[int]] = []
    for i, x in enumerate(boxes):
        if x is not None and x.strip():
            g = next((g for g in out if boxes[g[0]] == x), None) or next((g for g in out if same(x, boxes[g[0]])), None)
            g.append(i) if g else out.append([i])
    return sorted(out, key=len, reverse=True)


def ballot(samples: list[dict], rng: random.Random) -> tuple[list[int], list[int]]:
    """(good, bad): up to KEEP finished answers of the largest group and up to KEEP answers outside it. Two empty lists when no group is alone at the top with NEED answers."""
    g = groups([s["box"] for s in samples])
    if not g or len(g[0]) < NEED or len(g) > 1 and len(g[1]) == len(g[0]):
        return [], []
    good, bad = [i for i in g[0] if samples[i]["finish"] == "stop"], [i for i in range(len(samples)) if i not in g[0]]
    return rng.sample(good, min(KEEP, len(good))), rng.sample(bad, min(KEEP, len(bad)))


def marked(samples: list[dict], rng: random.Random) -> tuple[list[int], list[int]]:
    """(good, bad) by the answer key: up to KEEP finished right answers and up to KEEP wrong ones. Two empty lists when no finished answer is right."""
    good, bad = [i for i, s in enumerate(samples) if s["right"] and s["finish"] == "stop"], [i for i, s in enumerate(samples) if not s["right"]]
    return (rng.sample(good, min(KEEP, len(good))), rng.sample(bad, min(KEEP, len(bad)))) if good else ([], [])


def training_set(rows: list[dict], P: list[dict], tok, choose=ballot) -> tuple[list[dict], list[tuple[dict, dict]], dict]:
    """Good answers for SFT, (good, bad) pairs for DPO, and what the votes were worth. As for every SFT and DPO run here, endless repeats are cut and
    answers end 32 tokens after their first box, unless a later box holds the answer that was voted on."""
    import torch
    from compile_v2 import clean, cut_after_box
    from src.eval_harness.verifiers import extract_boxed

    gold, sft, dpo, right, used, info = {p["id"]: p["gold"] for p in P}, [], [], [], 0, {}
    for r in rows:
        n = len(r["prompt_ids"])

        def seq(i: int) -> list[dict]:
            s = r["samples"][i]; q, one = clean([{"ids": torch.tensor(r["prompt_ids"] + s["ids"]), "p_len": n, "g_len": len(s["ids"])}], CAP)  # noqa: B023
            if q:
                q2, two = cut_after_box(q, tok)
                if two["cut_after_box"] and extract_boxed(tok.decode(q2[0]["ids"][n:])) == s["box"]:  # noqa: B023
                    q, one = q2, one | two
            for k, v in one.items():
                info[k] = info.get(k, 0) + v
            return q
        good, bad = choose(r["samples"], random.Random(f"{SEED} {r['id']}")); g, b = [q for i in good for q in seq(i)], [q for i in bad for q in seq(i)]
        if g:
            used += 1; sft += g; dpo += [(g[k % len(g)], b[k % len(b)]) for k in range(max(len(g), len(b)))] if b else []
            if gold[r["id"]]:
                right.append(r["samples"][good[0]]["right"])
    every = [s["right"] for r in rows if gold[r["id"]] for s in r["samples"]]
    return sft, dpo, {"problems": len(rows), "problems with a vote": used, "good answers": len(sft), "pairs": len(dpo), "one answer is right": round(100 * float(np.mean(every)), 1), "the vote is right": round(100 * float(np.mean(right)), 1), **info}


# ---------------------------------------------------------------- writing
class Engine:
    def __init__(self, adapters: dict[str, str], a: argparse.Namespace):
        from src.eval_harness.native_adapter import build_llm

        self.llm = build_llm(REPO, adapters, RANK, dtype=a.dtype, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs, max_model_len=CAP + 2048, enable_prefix_caching=True, seed=0)

    def ask(self, prompts: list[str], arm: str | None, n: int, temp: float, seed: int) -> list:
        from step1_teacher_eval_audit import stop_rules
        from vllm import SamplingParams

        outs = self.llm.generate(prompts, SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=CAP, seed=seed, **stop_rules("simplerl", "student_1.7b")), lora_request=arm)
        assert all(o.prompt in (None, p) and len(o.outputs) == n for p, o in zip(prompts, outs)); return outs

    def log_probs(self, seqs: list[dict], arm: str | None) -> list[list[float]]:
        """Log-prob of every answer token of finished answers."""
        from vllm import SamplingParams

        outs = self.llm.generate([{"prompt_token_ids": q["ids"]} for q in seqs], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0), lora_request=arm)
        return [[x[t].logprob for x, t in zip(o.prompt_logprobs[q["p_len"]:], q["ids"][q["p_len"]:])] for q, o in zip(seqs, outs)]


def rows_of(ps: list[dict], outs: list, ids: bool) -> list[dict]:
    from analyze_v2 import grade
    from src.eval_harness.verifiers import extract_boxed

    out = []
    for p, o in zip(ps, outs):
        s = [{"text": c.text, "n_tokens": len(c.token_ids), "finish": c.finish_reason, "box": extract_boxed(c.text), "right": grade(c.text, p["gold"], "simplerl") if p["gold"] else None} | ({"ids": list(c.token_ids)} if ids else {}) for c in o.outputs]
        out.append({"id": p["id"], "n": p["n"], "samples": s} | ({"prompt_ids": list(o.prompt_token_ids)} if ids else {}))
    return out


def there(file: Path, ps: list[dict]) -> bool:
    """Is the file there, and is it about exactly these problems?"""
    if not file.exists():
        return False
    rows = load(file); rows = rows["rows"] if isinstance(rows, dict) else rows
    if [r["id"] for r in rows] != [p["id"] for p in ps]:
        raise SystemExit(f"{file} is about other problems. Move it away.")
    return True


def greedy(e: Engine, P: list[dict], arm: str | None, file: Path) -> None:
    ps, t0 = part(P, (PICK[0], JUDGE[1])), time.time()
    if not there(file, ps):
        save(file, rows_of(ps, e.ask([p["prompt"] for p in ps], arm, 1, 0.0, 1), False))
    s = {k: [r["samples"][0] for r in part(load(file), v)] for k, v in dict(practice=PICK, judged=JUDGE).items()}
    print("GREEDY", file.name, {k: f"{100 * np.mean([x['right'] for x in v]):.1f}% right, {np.mean([x['n_tokens'] for x in v]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in v]):.1f}%" for k, v in s.items() if v}, f"{time.time() - t0:.0f}s", flush=True)


def vote_files(P: list[dict]) -> dict[str, list[dict]]:
    """The first SMALL fit problems are written and timed on their own; the rest in blocks, so that a stop costs one block."""
    fit = part(P, FIT); return {"votes_small.json.gz": fit[:SMALL]} | {f"votes_rest{k}.json.gz": fit[lo:lo + BLOCK] for k, lo in enumerate(range(SMALL, len(fit), BLOCK))}


def write(a: argparse.Namespace) -> None:
    P, out, arm = read(a.problems), Path(a.out), None if a.start == "none" else "start"; jobs, eval_ps = vote_files(P), part(P, (PICK[0], JUDGE[1]))
    if all([there(out / "greedy__start.json.gz", eval_ps), (out / "check.json").exists(), *(there(out / f, ps) for f, ps in jobs.items())]):
        return print("WRITTEN BEFORE")
    e = Engine({"start": a.start} if arm else {}, a); greedy(e, P, arm, out / "greedy__start.json.gz")
    for f, ps in jobs.items():
        if not there(out / f, ps):
            t0 = time.time(); outs = e.ask([p["prompt"] for p in ps], arm, N_VOTES, T_VOTES, SEED); t = time.time() - t0; n = sum(len(c.token_ids) for o in outs for c in o.outputs)
            save(out / f, {"seconds": round(t), "tokens": n, "rows": rows_of(ps, outs, True)}); print(f"VOTES {f}: {len(ps)} problems, {n} tokens in {t:.0f}s, {n / t:.0f}/s", flush=True)
    if not (out / "check.json").exists():  # the trainer must see the same model: log-probs of six answers, plain and with the adapter
        q = [{"ids": r["prompt_ids"] + s["ids"], "p_len": len(r["prompt_ids"]), "g_len": len(s["ids"])} for r in load(out / "votes_small.json.gz")["rows"][:6] for s in r["samples"][:1]]
        save(out / "check.json", {"seqs": q, "plain": e.log_probs(q, None), "start": e.log_probs(q, arm)})
    print("WRITEEND", flush=True)


# ---------------------------------------------------------------- training
def far(a: list[list[float]], b: list[list[float]]) -> float:
    return float(np.mean([abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q, strict=True)]))


def train(a: argparse.Namespace) -> None:
    import torch
    from src.compiler.fit_passes import measure_free_tokens
    from src.compiler.offline_baselines import _load_start, fit_rank1_offline_dpo, fit_rank1_offline_sft
    from src.compiler.offline_compiler import forward_selected_chosen_logprobs, load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters
    from transformers import AutoTokenizer

    out, P, dev = Path(a.out), read(a.problems), "cuda" if torch.cuda.is_available() else "cpu"; start = None if a.start == "none" else a.start
    todo = [(w, s) for s in a.sizes for w in SETTINGS if not (out / f"{w}_{s}.json").exists()]
    if not todo:
        return print("TRAINED BEFORE")
    model = load_text_causal_lm(a.repo, device=dev, dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad = False
    ads = attach_rank_adapters(model, rank=2 if start else 1); pad, tok, C = 151643, AutoTokenizer.from_pretrained(a.repo), load(out / "check.json")  # the shift adapter stays as it is; a second rank learns the votes beside it

    @torch.no_grad()
    def says() -> list[list[float]]:
        model.eval(); r = []
        for q in C["seqs"]:
            ids = torch.tensor([q["ids"]], device=dev); pos = torch.arange(q["p_len"] - 1, len(q["ids"]) - 1, device=dev)
            r.append(forward_selected_chosen_logprobs(model, ids, None, torch.zeros_like(pos), pos, ids[0, pos + 1]).tolist())
        return r

    plain = says(); gap = {"plain": far(plain, C["plain"])}  # adapters start at zero
    if start:
        assert _load_start(ads, start, "random") == 1; on = says(); gap |= {"start": far(on, C["start"]), "the adapter moves them by": far(on, plain)}
    print("CHECK trainer against engine, mean difference of log-probs:", gap, flush=True)
    if gap["plain"] > a.tolerance or start and (gap["start"] > a.tolerance or gap["the adapter moves them by"] < 2 * gap["start"]):
        raise SystemExit("the trainer and the engine do not run the same model")
    first, *more = (load(out / f)["rows"] for f in vote_files(P)); data = {"small": first, "full": sum(more, first)}
    free = measure_free_tokens(model, 150000) if dev == "cuda" else None
    for way, size in todo:
        sft, dpo, info = training_set(data[size], P, tok, marked if a.key else ballot); print("VOTES", size, json.dumps(info), flush=True); t0 = time.time()
        while True:  # the split into passes does not change the gradient, so starting again is safe
            kw = dict(pad_token_id=pad, batch_size=16, seed=SEED, device=dev, pass_tokens=min(free or 2200, 8800), free_tokens=free, start=start, loss_scale=a.loss_scale, save_path=out / f"{way}_{size}.pt", **SETTINGS[way])
            try:
                fit = fit_rank1_offline_sft(model, ads, sft, **kw) if way == "sft" else fit_rank1_offline_dpo(model, ads, [g for g, _ in dpo], [b for _, b in dpo], **kw); break
            except torch.OutOfMemoryError:
                if free is None or free < 200:
                    raise
                free = int(0.6 * free); print("out of memory, again with", free, "free tokens", flush=True)
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        save(out / f"{way}_{size}.json", {"marked by": "key" if a.key else "votes", "votes": info, "fit": fit, "seconds": round(time.time() - t0), "check": says()}); print("TRAINED", way, size, f"{time.time() - t0:.0f}s", {k: v for k, v in fit.items() if k.startswith(("epoch_", "fit_", "loss_scale", "fixed"))}, flush=True)
    print("TRAINEND", flush=True)


def judge(a: argparse.Namespace) -> None:
    P, out = read(a.problems), Path(a.out); arms = [f"{w}_{s}" for s in reversed(a.sizes) for w in SETTINGS]
    if all([there(out / f"greedy__{k}.json.gz", part(P, (PICK[0], JUDGE[1]))) for k in arms]):
        return print("JUDGED BEFORE")
    e, C = Engine({k: str(out / f"{k}.pt") for k in arms}, a), load(out / "check.json")
    plain = e.log_probs(C["seqs"], None)
    for k in arms:
        want, got = load(out / f"{k}.json")["check"], e.log_probs(C["seqs"], k); gap, moved = far(got, want), far(got, plain); print("CHECK", k, f"engine against trainer {gap:.4f}, the adapter moves log-probs by {moved:.4f}", flush=True)
        if gap > a.tolerance:
            raise SystemExit(f"{k}: the engine does not run the trained adapter")
        if moved < 2 * gap:
            print("CHECK", k, "moves so little that this check cannot tell it from no adapter", flush=True)
        greedy(e, P, k, out / f"greedy__{k}.json.gz")
    print("JUDGEEND", flush=True)


# ---------------------------------------------------------------- the answer
def verdict(a: argparse.Namespace) -> dict:
    ways, taken, practice, ids = {}, {}, {}, None  # ways[arm][way]: right or wrong per judged problem
    for folder, (zero, small, full) in ((a.none, "AbB"), (a.shift, "CdD")):
        for name, arms in ((zero, ["start"]), (small, [f"{w}_small" for w in SETTINGS]), (full, [f"{w}_full" for w in SETTINGS])):
            got = {k: load(Path(folder) / f"greedy__{k}.json.gz") for k in arms}; hit = lambda k, span: 100 * np.array([float(r["samples"][0]["right"]) for r in part(got[k], span)])  # noqa: E731, B023
            for k in arms:
                now = [r["id"] for r in part(got[k], JUDGE)]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids) == JUDGE[1] - JUDGE[0] - 1 - len(TWICE)
            practice[name] = {k: round(float(hit(k, PICK).mean()), 1) for k in arms}; taken[name] = max(arms, key=lambda k: hit(k, PICK).mean())  # noqa: B023  a tie goes to the first, SFT
            ways[name] = {k: hit(k, JUDGE) for k in arms}
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); q = lambda v: np.quantile(v[draw].mean(1), (0.025, 0.975)).round(1).tolist()  # noqa: E731
    right = {k: v[taken[k]] for k, v in ways.items()}; diff = lambda x, y: {"points": round(float((x - y).mean()), 2), "ci": q(x - y)}  # noqa: E731
    less = {f"{x} - {y}": diff(right[x], right[y]) for x, y in ("CB", "DB", "Cb", "CA", "BA", "bA", "db", "DC")}
    against = {f"{x} - {y}": {k: diff(right[x], v) for k, v in ways[y].items()} for x, y in ("CB", "DB", "Cb")}; ok = lambda k: all(d["points"] >= 5 and d["ci"][0] > 0 for d in against[k].values())  # noqa: E731
    worked = max(float((v - right["A"]).mean()) for v in ways["B"].values()) >= 2; first = ok("C - B") or ok("D - B")
    res = {"problems": len(ids), "right": {k: {"taken": taken[k], "judged": round(float(v.mean()), 2), "ci": q(v), "practice, every way": practice[k], "judged, every way": {w: round(float(x.mean()), 1) for w, x in ways[k].items()}} for k, v in right.items()}, "minus": less, "against every way": against,
           "self-training worked": worked, "1. the shift adds what votes lack": ("yes" if first else "too little to carry") if worked else "not decided", "2. the shift saves time": ("yes" if ok("C - b") else "no") if worked else "not decided"}
    print(json.dumps(res, indent=1)); return res


def workout(a: argparse.Namespace) -> dict:
    """PREREGISTERED_WORKOUT.md: A plain, B own votes, C shift adapter, K one round marked by the key, K2 a second round on top of K."""
    want = {"A": (a.none, ["start"]), "B": (a.none, [f"{w}_full" for w in SETTINGS]), "C": (a.shift, ["start"]), "K": (a.first, [f"{w}_full" for w in SETTINGS]), "K2": (a.second, [f"{w}_full" for w in SETTINGS])}; ways, taken, practice, ids = {}, {}, {}, None
    for name, (folder, arms) in want.items():
        got = {k: load(Path(folder) / f"greedy__{k}.json.gz") for k in arms}; hit = lambda k, span: 100 * np.array([float(r["samples"][0]["right"]) for r in part(got[k], span)])  # noqa: E731, B023
        for k in arms:
            now = [r["id"] for r in part(got[k], JUDGE)]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids) == JUDGE[1] - JUDGE[0] - 1 - len(TWICE)
        practice[name] = {k: round(float(hit(k, PICK).mean()), 1) for k in arms}; taken[name] = max(arms, key=lambda k: hit(k, PICK).mean()); ways[name] = {k: hit(k, JUDGE) for k in arms}  # noqa: B023
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); q = lambda v: np.quantile(v[draw].mean(1), (0.025, 0.975)).round(1).tolist()  # noqa: E731
    right = {k: v[taken[k]] for k, v in ways.items()}; diff = lambda x, y: {"points": round(float((x - y).mean()), 2), "ci": q(x - y)}  # noqa: E731
    minus = {f"{x} - {y}": diff(right[x], right[y]) for x, y in (("K", "A"), ("K", "B"), ("K", "C"), ("K2", "K"), ("K2", "B"), ("K2", "C"), ("K2", "A"))}; over, over2 = ({k: diff(right[x], v) for k, v in ways[y].items()} for x, y in (("K", "B"), ("K2", "K")))
    ok = lambda d, need: d["points"] >= need and d["ci"][0] > 0  # noqa: E731
    res = {"problems": len(ids), "right": {k: {"taken": taken[k], "judged": round(float(v.mean()), 2), "ci": q(v), "practice, every way": practice[k], "judged, every way": {w: round(float(x.mean()), 1) for w, x in ways[k].items()}} for k, v in right.items()}, "minus": minus, "K against every way of B": over, "K2 against every way of K": over2,
           "1. the key adds what votes lack": "yes" if ok(minus["K - A"], 3) and all(ok(d, 3) for d in over.values()) else "not shown", "2. a second round climbs": "yes" if ok(minus["K2 - A"], 0) and all(ok(d, 2) for d in over2.values()) else "not shown",
           "training": {f"{n} {w}": load(Path(f) / f"{w}_full.json")["votes"] for n, f in (("B", a.none), ("K", a.first), ("K2", a.second)) for w in SETTINGS}}
    print(json.dumps(res, indent=1)); return res


def best(a: argparse.Namespace) -> str:
    """The way with more right answers on practice problems; a tie goes to SFT. Prints its adapter."""
    k = max(SETTINGS, key=lambda w: sum(bool(r["samples"][0]["right"]) for r in part(load(Path(a.out) / f"greedy__{w}_full.json.gz"), PICK))); print(Path(a.out) / f"{k}_full.pt"); return k


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("out")
    for name, f in (("write", write), ("train", train), ("judge", judge)):
        p = sub.add_parser(name); p.set_defaults(run=f); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--start", required=True); p.add_argument("--dtype", default="float16"); p.add_argument("--repo", default=REPO)
        p.add_argument("--memory", type=float, default=0.88); p.add_argument("--max-seqs", type=int, default=160); p.add_argument("--tolerance", type=float, default=0.05); p.add_argument("--loss-scale", type=float, default=1024.0)
        p.add_argument("--key", action="store_true"); p.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("none"); p.add_argument("shift")
    p = sub.add_parser("workout"); p.set_defaults(run=workout); [p.add_argument(k) for k in ("none", "shift", "first", "second")]
    p = sub.add_parser("best"); p.set_defaults(run=best); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
