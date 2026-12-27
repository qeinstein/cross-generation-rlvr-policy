"""Does the RL change hold more than the model's own votes? (PREREGISTERED_VOTES.md)

  python scripts/votes.py problems OUT.json                          # laptop: fit, practice and judged problems (192-2175 of the usual order)
  python scripts/votes.py write P.json OUT --start none|FILE.pt      # GPU, vLLM: greedy answers of the start model, then 8 answers per fit problem
  python scripts/votes.py train P.json OUT --start none|FILE.pt      # GPU, torch: SFT and DPO on the votes of 128 and of 832 problems
  python scripts/votes.py judge P.json OUT --start none|FILE.pt      # GPU, vLLM: greedy answers with every trained adapter
  python scripts/votes.py verdict OUT_NONE OUT_C                     # anywhere

One OUT folder per start: the plain host (arms A, b, B) and the shift adapter (arms C, d, D). Every finished file is kept and skipped on a second call.
True answers are used for the practice and judged scores and to report how good the votes are; training never sees them.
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
CAP, N_VOTES, T_VOTES, NEED, KEEP, SEED = 2048, 8, 0.7, 4, 2, 42
SETTINGS = {"sft": {"lr": 1e-3, "epochs": 3}, "dpo": {"lr": 3e-4, "epochs": 3, "beta": 0.1}}
SIZES = ("small", "full")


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
    assert len({p["id"] for p in out}) == JUDGE[1] - FIT[0]; out = [p for p in out if p["gold"] or p["n"] < PICK[0]]  # number 1906 has no printed answer
    save(Path(a.out), out); print({k: sum(lo <= p["n"] < hi for p in out) for k, (lo, hi) in dict(fit=FIT, pick=PICK, judge=JUDGE).items()})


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


def training_set(rows: list[dict], P: list[dict]) -> tuple[list[dict], list[tuple[dict, dict]], dict]:
    """Good answers for SFT, (good, bad) pairs for DPO, and what the votes were worth."""
    import torch
    from compile_v2 import clean

    gold, sft, dpo, right, used = {p["id"]: p["gold"] for p in P}, [], [], [], 0
    for r in rows:
        good, bad = ballot(r["samples"], random.Random(f"{SEED} {r['id']}"))
        seq = lambda i: {"ids": torch.tensor(r["prompt_ids"] + r["samples"][i]["ids"]), "p_len": len(r["prompt_ids"]), "g_len": len(r["samples"][i]["ids"])}  # noqa: E731, B023
        if good:
            used += 1; sft += (g := [seq(i) for i in good]); b = [seq(i) for i in bad]
            dpo += [(g[k % len(g)], b[k % len(b)]) for k in range(max(len(g), len(b)))] if b else []
            if gold[r["id"]]:
                right.append(r["samples"][good[0]]["right"])
    done = [(g, clean([b], CAP)) for g, b in dpo]; dpo = [(g, c[0]) for g, (c, _) in done if c]; info = {k: sum(i[k] for _, (_, i) in done) for k in ("dropped_short", "loops_cut")}  # endless repeats are cut, as for every DPO run here
    every = [s["right"] for r in rows if gold[r["id"]] for s in r["samples"]]
    return sft, dpo, {"problems": len(rows), "problems with a vote": used, "good answers": len(sft), "pairs": len(dpo), "one answer is right": round(100 * float(np.mean(every)), 1), "the vote is right": round(100 * float(np.mean(right)), 1), **info}


# ---------------------------------------------------------------- writing
class Engine:
    def __init__(self, adapters: dict[str, str], a: argparse.Namespace):
        from src.eval_harness.native_adapter import build_llm

        self.llm = build_llm(REPO, adapters, 1, dtype=a.dtype, gpu_memory_utilization=a.memory, max_num_seqs=a.max_seqs, max_model_len=CAP + 2048, enable_prefix_caching=True, seed=0)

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


def greedy(e: Engine, P: list[dict], arm: str | None, file: Path) -> None:
    ps, t0 = part(P, (PICK[0], JUDGE[1])), time.time()
    if not file.exists():
        save(file, rows_of(ps, e.ask([p["prompt"] for p in ps], arm, 1, 0.0, 1), False))
    s = {k: [r["samples"][0] for r in part(load(file), v)] for k, v in dict(practice=PICK, judged=JUDGE).items()}
    print("GREEDY", file.name, {k: f"{100 * np.mean([x['right'] for x in v]):.1f}% right, {np.mean([x['n_tokens'] for x in v]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in v]):.1f}%" for k, v in s.items() if v}, f"{time.time() - t0:.0f}s", flush=True)


def write(a: argparse.Namespace) -> None:
    P, out, arm = load(Path(a.problems)), Path(a.out), None if a.start == "none" else "start"; fit = part(P, FIT)
    jobs = {"small": fit[:SMALL], "rest": fit[SMALL:]}
    if all((out / f).exists() for f in ("greedy__start.json.gz", "check.json", "votes_small.json.gz", "votes_rest.json.gz")):
        return print("WRITTEN BEFORE")
    e = Engine({"start": a.start} if arm else {}, a); greedy(e, P, arm, out / "greedy__start.json.gz")
    for k, ps in jobs.items():
        if not (f := out / f"votes_{k}.json.gz").exists():
            t0 = time.time(); outs = e.ask([p["prompt"] for p in ps], arm, N_VOTES, T_VOTES, SEED); t = time.time() - t0; n = sum(len(c.token_ids) for o in outs for c in o.outputs)
            save(f, {"seconds": round(t), "tokens": n, "rows": rows_of(ps, outs, True)}); print(f"VOTES {k}: {len(ps)} problems, {n} tokens in {t:.0f}s, {n / t:.0f}/s", flush=True)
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
    from src.compiler.offline_baselines import fit_rank1_offline_dpo, fit_rank1_offline_sft
    from src.compiler.offline_compiler import forward_selected_chosen_logprobs, load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters, load_rank_adapters

    out, P, dev = Path(a.out), load(Path(a.problems)), "cuda" if torch.cuda.is_available() else "cpu"; start = None if a.start == "none" else a.start
    todo = [(w, s) for s in SIZES for w in SETTINGS if not (out / f"{w}_{s}.json").exists()]
    if not todo:
        return print("TRAINED BEFORE")
    model = load_text_causal_lm(a.repo, device=dev, dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad = False
    ads = attach_rank_adapters(model, rank=1); pad = 151643; C = load(out / "check.json")

    @torch.no_grad()
    def says() -> list[list[float]]:
        model.eval(); r = []
        for q in C["seqs"]:
            ids = torch.tensor([q["ids"]], device=dev); pos = torch.arange(q["p_len"] - 1, len(q["ids"]) - 1, device=dev)
            r.append(forward_selected_chosen_logprobs(model, ids, None, torch.zeros_like(pos), pos, ids[0, pos + 1]).tolist())
        return r

    plain = says(); gap = {"plain": far(plain, C["plain"])}  # adapters start at zero
    if start:
        assert load_rank_adapters(ads, start) == len(ads); on = says(); gap |= {"start": far(on, C["start"]), "the adapter moves them by": far(on, plain)}
    print("CHECK trainer against engine, mean difference of log-probs:", gap, flush=True)
    if gap["plain"] > a.tolerance or start and (gap["start"] > a.tolerance or gap["the adapter moves them by"] < 2 * gap["start"]):
        raise SystemExit("the trainer and the engine do not run the same model")
    small, rest = load(out / "votes_small.json.gz"), load(out / "votes_rest.json.gz"); data = {"small": small["rows"], "full": small["rows"] + rest["rows"]}
    free = measure_free_tokens(model, 150000) if dev == "cuda" else None
    for way, size in todo:
        sft, dpo, info = training_set(data[size], P); print("VOTES", size, json.dumps(info), flush=True); scale, t0 = a.loss_scale, time.time()
        while True:  # neither the split into passes nor the loss scale changes the gradient, so starting again is safe
            kw = dict(pad_token_id=pad, batch_size=16, seed=SEED, device=dev, pass_tokens=min(free or 2200, 8800), free_tokens=free, start=start, loss_scale=scale, save_path=out / f"{way}_{size}.pt", **SETTINGS[way])
            try:
                fit = fit_rank1_offline_sft(model, ads, sft, **kw) if way == "sft" else fit_rank1_offline_dpo(model, ads, [g for g, _ in dpo], [b for _, b in dpo], **kw); break
            except torch.OutOfMemoryError:
                if free is None or free < 200:
                    raise
                free = int(0.6 * free); print("out of memory, again with", free, "free tokens", flush=True)
            except FloatingPointError as x:
                if scale < 2:
                    raise
                scale /= 8; print(x, "- again with", scale, flush=True)
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        save(out / f"{way}_{size}.json", {"votes": info, "fit": fit, "loss_scale": scale, "seconds": round(time.time() - t0), "check": says()}); print("TRAINED", way, size, f"{time.time() - t0:.0f}s", {k: v for k, v in fit.items() if k.startswith(("epoch_", "fit_"))}, flush=True)
    print("TRAINEND", flush=True)


def judge(a: argparse.Namespace) -> None:
    P, out = load(Path(a.problems)), Path(a.out); arms = [f"{w}_{s}" for s in reversed(SIZES) for w in SETTINGS]
    if all((out / f"greedy__{k}.json.gz").exists() for k in arms):
        return print("JUDGED BEFORE")
    e, C = Engine({k: str(out / f"{k}.pt") for k in arms}, a), load(out / "check.json")
    plain = e.log_probs(C["seqs"], None)
    for k in arms:
        want, got = load(out / f"{k}.json")["check"], e.log_probs(C["seqs"], k); gap, moved = far(got, want), far(got, plain); print("CHECK", k, f"engine against trainer {gap:.4f}, the adapter moves log-probs by {moved:.4f}", flush=True)
        if gap > a.tolerance or moved < 2 * gap:
            raise SystemExit(f"{k}: the engine does not run the trained adapter")
        greedy(e, P, k, out / f"greedy__{k}.json.gz")
    print("JUDGEEND", flush=True)


# ---------------------------------------------------------------- the answer
def verdict(a: argparse.Namespace) -> dict:
    right, practice, ids, info = {}, {}, None, {}
    for folder, (zero, small, full) in ((a.none, "AbB"), (a.shift, "CdD")):
        for name, arms in ((zero, ["start"]), (small, [f"{w}_small" for w in SETTINGS]), (full, [f"{w}_full" for w in SETTINGS])):
            got = {k: load(Path(folder) / f"greedy__{k}.json.gz") for k in arms}; hit = lambda k, span: 100 * np.array([float(r["samples"][0]["right"]) for r in part(got[k], span)])  # noqa: E731, B023
            best = max(arms, key=lambda k: hit(k, PICK).mean())  # a tie goes to the first, SFT
            for k in arms:
                now = [r["id"] for r in part(got[k], JUDGE)]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids) == JUDGE[1] - JUDGE[0] - 1
            right[name], practice[name] = hit(best, JUDGE), round(float(hit(best, PICK).mean()), 1); info[name] = {"taken": best, "judged, every way": {k: round(float(hit(k, JUDGE).mean()), 1) for k in arms}}
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); q = lambda v: np.quantile(v[draw].mean(1), (0.025, 0.975)).round(1).tolist()  # noqa: E731
    less = {f"{x} - {y}": {"points": round(float((right[x] - right[y]).mean()), 2), "ci": q(right[x] - right[y])} for x, y in ("CB", "DB", "Cb", "CA", "BA", "bA", "db", "DC")}
    ok = lambda k: less[k]["points"] >= 5 and less[k]["ci"][0] > 0  # noqa: E731
    res = {"problems": len(ids), "right": {k: {"practice": practice[k], "judged": round(float(v.mean()), 2), "ci": q(v)} | info[k] for k, v in right.items()}, "minus": less,
           "1. the shift adds what votes lack": ok(max(("C - B", "D - B"), key=lambda k: less[k]["points"])), "2. the shift saves time": ok("C - b"), "3. self-training is a weak rival": less["B - A"]["points"] < 2}
    print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("out")
    for name, f in (("write", write), ("train", train), ("judge", judge)):
        p = sub.add_parser(name); p.set_defaults(run=f); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--start", required=True); p.add_argument("--dtype", default="float16"); p.add_argument("--repo", default=REPO)
        p.add_argument("--memory", type=float, default=0.88); p.add_argument("--max-seqs", type=int, default=160); p.add_argument("--tolerance", type=float, default=0.05); p.add_argument("--loss-scale", type=float, default=1024.0)
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("none"); p.add_argument("shift")
    x = ap.parse_args(); x.run(x)
