"""Practice in small rounds, marked by an answer key or by the model's own votes (PREREGISTERED_ROUNDS.md)

  python scripts/rounds.py problems OUT.json                   # laptop: the fit problems of the rounds and a judged set nobody has used
  python scripts/rounds.py write P.json OUT ROUND              # GPU, vLLM: K and V each write 8 answers to this round's problems (from round 2 on)
  python scripts/rounds.py train P.json OUT ROUND              # GPU, torch: each goes on from its last adapter
  python scripts/rounds.py judge P.json OUT --shift FILE.pt    # GPU, vLLM: greedy answers of the plain model, the shift adapter and rounds 1, 3 and 6
  python scripts/rounds.py verdict OUT                         # anywhere

OUT must hold votes_small.json.gz and check.json of the plain host from scripts/votes.py: round 1 is about those answers, the same for both arms.
Every finished file is kept and skipped on a second call. K sees the answers of the fit problems, V sees none; nobody trains on judged problems.
"""
import argparse
import difflib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from votes import N_VOTES, REPO, SEED, SETTINGS, T_VOTES, Engine, ballot, far, load, marked, rows_of, save, there, training_set  # noqa: E402

FIRST, SIZE, ROUNDS, JUDGED, SEEN = 192, 128, 6, (4224, 5248), 1024  # problems 0-1023 have been used for the shift adapter or the rounds
ARMS, SHOWN = {"K": marked, "V": ballot}, (1, 3, 6)


def problems(a: argparse.Namespace) -> None:
    import compile_v2 as cv
    from datasets import load_dataset
    from src.eval_harness.verifiers import extract_boxed

    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # noqa: E731
    ps, train, out, drop = cv.calibration_problems(SEED, JUDGED[1]), load_dataset("SevenAIGmbH/MATH-lighteval", "default", split="train"), [], []; old = [(norm(p["problem"]), set(norm(p["problem"]).split())) for p in ps[:SEEN]]
    for n in (*range(FIRST, FIRST + SIZE * ROUNDS), *range(*JUDGED)):
        p = ps[n]; r = train[int(p["id"].split("_")[-1])]; assert r["problem"] == p["problem"]; t = norm(p["problem"]); w = set(t.split()); gold = extract_boxed(r["solution"])
        if n >= JUDGED[0] and (not gold or any(len(w & fw) >= 0.7 * len(w | fw) and difflib.SequenceMatcher(None, t, f, autojunk=False).ratio() >= 0.9 for f, fw in old)):
            drop.append(n); continue
        out.append({"n": n, "id": p["id"], "gold": gold, "prompt": cv.audit.build_prompt(p["problem"], "simplerl")})
    assert len({p["id"] for p in out}) == len(out); save(Path(a.out), out); print(len(out), "problems,", sum(p["n"] >= JUDGED[0] for p in out), "judged; left out as near doubles of used ones:", drop)


def block(P: list[dict], r: int) -> list[dict]:
    lo = FIRST + (r - 1) * SIZE; return [p for p in P if lo <= p["n"] < lo + SIZE]


def answers(out: Path, arm: str, r: int) -> Path:
    return out / ("votes_small.json.gz" if r == 1 else f"answers_{arm}{r}.json.gz")


def report(name: str, rows: list[dict]) -> None:
    s = [x for r in rows for x in r["samples"] if x["right"] is not None]; print(name, f"{100 * np.mean([x['right'] for x in s]):.1f}% right, {np.mean([x['n_tokens'] for x in s]):.0f} tokens, cut off {100 * np.mean([x['finish'] == 'length' for x in s]):.1f}%", flush=True)


def write(a: argparse.Namespace) -> None:
    P, out, r = load(Path(a.problems)), Path(a.out), a.round; ps = block(P, r); assert r > 1 and len(ps) == SIZE
    if all(there(answers(out, arm, r), ps) for arm in ARMS) and (out / f"check{r}.json").exists():
        return print("WRITTEN BEFORE")
    e, C = Engine({arm: str(out / f"{arm}{r - 1}.pt") for arm in ARMS}, a), load(out / "check.json")["seqs"]
    for arm in ARMS:
        if not there(answers(out, arm, r), ps):
            t0 = time.time(); outs = e.ask([p["prompt"] for p in ps], arm, N_VOTES, T_VOTES, SEED + r)
            save(answers(out, arm, r), {"seconds": round(time.time() - t0), "tokens": sum(len(c.token_ids) for o in outs for c in o.outputs), "rows": rows_of(ps, outs, True)})
        report(f"ROUND {r} {arm} writes:", load(answers(out, arm, r))["rows"])
    save(out / f"check{r}.json", {arm: e.log_probs(C, arm) for arm in ARMS}); print("WRITEEND", flush=True)


def train(a: argparse.Namespace) -> None:
    import torch
    from src.compiler.fit_passes import measure_free_tokens
    from src.compiler.offline_baselines import _load_start, fit_rank1_offline_dpo
    from src.compiler.offline_compiler import forward_selected_chosen_logprobs, load_text_causal_lm
    from src.compiler.rank_adapter import attach_rank_adapters
    from transformers import AutoTokenizer

    P, out, r, dev = load(Path(a.problems)), Path(a.out), a.round, "cuda" if torch.cuda.is_available() else "cpu"; todo = [arm for arm in ARMS if not (out / f"{arm}{r}.json").exists()]
    if not todo:
        return print("TRAINED BEFORE")
    model = load_text_causal_lm(a.repo, device=dev, dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad = False
    ads = attach_rank_adapters(model, rank=1); pad, tok, C = 151643, AutoTokenizer.from_pretrained(a.repo), load(out / "check.json")

    @torch.no_grad()
    def says() -> list[list[float]]:
        model.eval(); res = []
        for q in C["seqs"]:
            ids = torch.tensor([q["ids"]], device=dev); pos = torch.arange(q["p_len"] - 1, len(q["ids"]) - 1, device=dev)
            res.append(forward_selected_chosen_logprobs(model, ids, None, torch.zeros_like(pos), pos, ids[0, pos + 1]).tolist())
        return res

    plain = says(); gap = far(plain, C["plain"]); print(f"CHECK plain, trainer against engine {gap:.4f}", flush=True)  # adapters start at zero
    if gap > a.tolerance:
        raise SystemExit("the trainer and the engine do not run the same model")
    free = measure_free_tokens(model, 150000) if dev == "cuda" else None
    for arm in todo:
        start = str(out / f"{arm}{r - 1}.pt") if r > 1 else None
        if start:  # the engine wrote this round's answers with exactly this adapter
            assert _load_start(ads, start, "random") == 0; on, want = says(), load(out / f"check{r}.json")[arm]; gap, moved = far(on, want), far(on, plain); print(f"CHECK {arm}{r - 1} trainer against engine {gap:.4f}, the adapter moves log-probs by {moved:.4f}", flush=True)
            if gap > a.tolerance or moved < 2 * gap:
                raise SystemExit("the trainer and the engine do not run the same adapter")
        rows = load(answers(out, arm, r))["rows"]; assert [x["id"] for x in rows] == [p["id"] for p in block(P, r)]
        _, dpo, info = training_set(rows, P, tok, ARMS[arm]); print(f"ROUND {r} {arm} learns from", json.dumps(info), flush=True); t0 = time.time()
        while True:  # the split into passes does not change the gradient, so starting again is safe
            try:
                fit = fit_rank1_offline_dpo(model, ads, [g for g, _ in dpo], [b for _, b in dpo], pad_token_id=pad, batch_size=16, seed=SEED, device=dev, pass_tokens=min(free or 2200, 8800), free_tokens=free, start=start, loss_scale=a.loss_scale, save_path=out / f"{arm}{r}.pt", **SETTINGS["dpo"]); break
            except torch.OutOfMemoryError:
                if free is None or free < 200:
                    raise
                free = int(0.6 * free); print("out of memory, again with", free, "free tokens", flush=True)
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        save(out / f"{arm}{r}.json", {"answers": info, "fit": fit, "seconds": round(time.time() - t0), "check": says()}); print(f"TRAINED {arm}{r} {time.time() - t0:.0f}s", {k: v for k, v in fit.items() if k.startswith(("epoch_", "loss_scale", "fixed"))}, flush=True)
    print("TRAINEND", flush=True)


def judge(a: argparse.Namespace) -> None:
    P, out = load(Path(a.problems)), Path(a.out); ps = [p for p in P if p["n"] >= JUDGED[0]]; mine = [f"{arm}{r}" for r in reversed(SHOWN) for arm in ARMS]; arms = [*mine, "C", "A"]
    if all(there(out / f"judged_{k}.json.gz", ps) for k in arms):
        return print("JUDGED BEFORE")
    e, base, own = Engine({k: str(out / f"{k}.pt") for k in mine} | {"C": a.shift}, a), load(out / "check.json"), load(Path(a.shift_check))  # C was checked on six answers of its own
    for k in arms:
        arm, C = None if k == "A" else k, own if k == "C" else base; got = e.log_probs(C["seqs"], arm); want = C["plain"] if k == "A" else C["start"] if k == "C" else load(out / f"{k}.json")["check"]; gap, moved = far(got, want), far(got, C["plain"]); print(f"CHECK {k} engine against {'the vote test' if k in 'AC' else 'trainer'} {gap:.4f}, moved by {moved:.4f}", flush=True)
        if gap > a.tolerance or k != "A" and moved < 2 * gap:
            raise SystemExit(f"{k}: the engine does not run this adapter")
        if not there(out / f"judged_{k}.json.gz", ps):
            save(out / f"judged_{k}.json.gz", rows_of(ps, e.ask([p["prompt"] for p in ps], arm, 1, 0.0, 1), False))
        report(f"JUDGED {k}:", load(out / f"judged_{k}.json.gz"))
    print("JUDGEEND", flush=True)


def verdict(a: argparse.Namespace) -> dict:
    names, v, ids, cut = ["A", "C", *(f"{arm}{r}" for arm in ARMS for r in SHOWN)], {}, None, {}
    for k in names:
        rows = load(Path(a.out) / f"judged_{k}.json.gz"); now = [r["id"] for r in rows]; ids = ids or now; assert now == ids and len(set(ids)) == len(ids)
        v[k] = 100 * np.array([float(r["samples"][0]["right"]) for r in rows]); cut[k] = round(100 * float(np.mean([r["samples"][0]["finish"] == "length" for r in rows])), 1)
    draw = np.random.default_rng(0).integers(len(ids), size=(10000, len(ids))); q = lambda x: np.quantile(x[draw].mean(1), (0.025, 0.975)).round(1).tolist()  # noqa: E731
    d = {f"{x} - {y}": {"points": round(float((v[x] - v[y]).mean()), 2), "ci": q(v[x] - v[y])} for x, y in (("K6", "A"), ("K6", "V6"), ("K6", "K1"), ("K6", "C"), ("K6", "V3"), ("K6", "V1"), ("V6", "A"), ("V3", "A"), ("V1", "A"), ("K1", "A"), ("V6", "V1"), ("V6", "C"), ("K1", "V1"), ("K3", "K1"), ("K3", "V3"), ("C", "A"))}; ok = lambda k, need: d[k]["points"] >= need and d[k]["ci"][0] > 0; works, free = ok("K6 - A", 5), [f"K6 - V{r}" for r in SHOWN]  # noqa: E731
    work = {arm: {"tokens written": sum(load(answers(Path(a.out), arm, r))["tokens"] for r in range(1, ROUNDS + 1)), "seconds writing": sum(load(answers(Path(a.out), arm, r))["seconds"] for r in range(1, ROUNDS + 1)), "seconds training": sum(load(Path(a.out) / f"{arm}{r}.json")["seconds"] for r in range(1, ROUNDS + 1)), "rounds": [load(Path(a.out) / f"{arm}{r}.json")["answers"] for r in range(1, ROUNDS + 1)]} for arm in ARMS}
    res = {"problems": len(ids), "right": {k: {"judged": round(float(x.mean()), 1), "ci": q(x), "cut off": cut[k]} for k, x in v.items()}, "minus": d, "1. practice in rounds works": {"K": "yes" if works else "not shown", "V": "yes" if ok("V6 - A", 5) else "not shown"},
           "2. it climbs with the rounds": "yes" if works and ok("K6 - K1", 3) else "not shown", "3. the key is worth carrying": "yes" if works and all(ok(k, 3) for k in free) else "no" if any(d[k]["ci"][1] < 3 for k in free) else "undecided", "4. the workout beats the muscle": "yes" if works and ok("K6 - C", 0) else "not shown", "work": work}
    print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("problems"); p.set_defaults(run=problems); p.add_argument("out")
    for name, f in (("write", write), ("train", train), ("judge", judge)):
        p = sub.add_parser(name); p.set_defaults(run=f); p.add_argument("problems"); p.add_argument("out"); p.add_argument("--dtype", default="float16"); p.add_argument("--repo", default=REPO); p.add_argument("--memory", type=float, default=0.88); p.add_argument("--max-seqs", type=int, default=160)
        p.add_argument("--tolerance", type=float, default=0.01); p.add_argument("--loss-scale", type=float, default=1024.0)
        if name == "judge":
            p.add_argument("--shift", required=True); p.add_argument("--shift-check", required=True)
        else:
            p.add_argument("round", type=int, choices=range(1, ROUNDS + 1))
    p = sub.add_parser("verdict"); p.set_defaults(run=verdict); p.add_argument("out")
    x = ap.parse_args(); x.run(x)
