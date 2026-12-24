"""Step 2 of PREREGISTERED_GADGET.md: one recipe trained on several families, then installed in a family it has never met.

  python scripts/gadget_step2.py run --practice REPO=FOLDER ... --unseen REPO=FOLDER --texts T.json --out OUT --cards 4
  python scripts/gadget_step2.py verdict OUT --out VERDICT.json

Arms: `joint` (one recipe, all practice hosts, two cards), `own_unseen` (a recipe trained in the unseen host itself: what there is to reach) and
`own_K` (a recipe trained in practice host K alone; also installed in the unseen host, to see what several families add). Learning rates are
compared on the choice problems of the hosts an arm trains on, so the unseen host plays no part in anything about `joint` and `own_K`.
Cards work in pairs: a pair does one joint run, or two runs of one host side by side. Started again in the same OUT, it keeps every finished run.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gadget_step1 import MORE, SHUFFLES, Card, step_beyond, table  # noqa: E402

GRID, SEEDS, RATE = [1e-4, 3e-4, 1e-3], 3, 3e-4  # RATE: the best one of step 1, for the one-host runs of the practice hosts


def split_cards(specs: list[str]) -> list[str]:
    """Practice hosts over two cards, in turn."""
    return [f"{s}@cuda:{i % 2}" for i, s in enumerate(specs)]


def finished(f: Path) -> dict | None:
    """The result of a run or test that an earlier start of this script completed."""
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def run(a: argparse.Namespace) -> None:
    out, t0 = Path(a.out), time.time(); runs = out / "runs"; runs.mkdir(parents=True, exist_ok=True)
    say = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)  # noqa: E731
    arms = {"joint": dict(hosts=split_cards(a.practice), wide=True, grid=GRID, seeds=SEEDS), "own_unseen": dict(hosts=[a.unseen], wide=False, grid=GRID, seeds=SEEDS)}
    arms |= {f"own_{i}": dict(hosts=[h], wide=False, grid=[RATE], seeds=SEEDS) for i, h in enumerate(a.practice)}
    for s in arms.values():
        s |= {"tried": {}, "failed": [], "extra": 0, "stage": "grid", "open": 0, "best": None}
    lock, todo = threading.RLock(), []

    def put(arm: str, lr: float, seed: int) -> None:
        arms[arm]["open"] += 1; todo.append((arm, lr, seed))

    def after(arm: str) -> None:
        s = arms[arm]
        if s["stage"] == "grid" and s["tried"]:
            more = step_beyond(s["tried"])
            if more is not None and s["extra"] < MORE:
                s["extra"] += 1; say(f"{arm}: best at the end of the grid, adding {more:g}"); put(arm, more, 0); return
            s["best"], s["stage"], s["still_at_the_end"] = max(s["tried"], key=s["tried"].get), "seeds", more is not None
            say(f"{arm}: chose {s['best']:g}")
            for seed in range(1, s["seeds"]):
                put(arm, s["best"], seed)
            return
        s["stage"] = "done"; (out / "choice.json").write_text(json.dumps(arms, indent=1))

    def one(card: Card, arm: str, lr: float, seed: int) -> None:
        name = f"{arm}_lr{lr:g}_s{seed}"; r = finished(runs / f"{name}.json"); ok = r is not None and (runs / f"{name}.pt").exists()
        if not ok:
            fresh(card, arms[arm]["hosts"])
        for attempt in range(0 if ok else 2):
            try:
                ok = card.ask(runs / f"{name}.log", ("fit", "--arm", "words", "--hosts", *arms[arm]["hosts"], "--texts", a.texts, "--lr", str(lr), "--seed", str(seed), "--out", str(runs / name),
                                                     "--pass-tokens", str(a.wide_tokens if arms[arm]["wide"] else a.pass_tokens)))
                r = json.loads((runs / f"{name}.json").read_text()) if ok else None
            except Exception as e:  # noqa: BLE001
                ok = False; say(name, repr(e))
            if ok:
                break
            card.close(); say("broke:", name, "attempt", attempt + 1)
        with lock:
            s = arms[arm]
            if ok:
                c = list(r["choice"].values()); say(f"{name} on {card.gpu}: choice {' '.join(f'{x:.1f}' for x in c)}, seen {' '.join(f'{x:.1f}' for x in r['seen'].values())}, {r['train_seconds']}s of training")
                if seed == 0:
                    s["tried"][lr] = sum(c) / len(c)
            else:
                s["failed"].append(name)
            s["open"] -= 1
            if s["open"] == 0:
                after(arm)

    def fresh(card: Card, hosts: list[str]) -> None:
        """A new process for other hosts: five models do not fit on a card."""
        if getattr(card, "hosts", None) != hosts:
            card.close(); card.hosts = hosts

    def take(wide: bool, card: Card):
        """The next run, if possible one of the hosts that this card holds already."""
        with lock:
            fit = [i for i, j in enumerate(todo) if arms[j[0]]["wide"] == wide]
            i = next((i for i in fit if arms[todo[i][0]]["hosts"] == getattr(card, "hosts", None)), fit[0] if fit else None)
            return None if i is None else todo.pop(i)

    def pair(first: int) -> None:
        both, single = Card(f"{first},{first + 1}"), [Card(first), Card(first + 1)]
        while any(s["stage"] != "done" for s in arms.values()):
            job = take(True, both)
            if job:
                [c.close() for c in single]; one(both, *job); continue
            jobs = [(c, j) for c in single if (j := take(False, c))]
            if not jobs:
                time.sleep(1); continue
            both.close(); t = [threading.Thread(target=one, args=(c, *j)) for c, j in jobs]
            [x.start() for x in t]; [x.join() for x in t]
        [c.close() for c in (both, *single)]

    with lock:
        for arm, s in arms.items():
            for lr in s["grid"]:
                put(arm, lr, 0)
    w = [threading.Thread(target=pair, args=(i,)) for i in range(0, a.cards, 2)]; [x.start() for x in w]; [x.join() for x in w]
    (out / "choice.json").write_text(json.dumps(arms, indent=1)); say("failed runs:", [x for s in arms.values() for x in s["failed"]])

    # the test problems, once: joint files everywhere, one-family files at home and in the unseen host, shuffles in the unseen host
    files = lambda k: [str(runs / f"{k}_lr{arms[k]['best']:g}_s{s}.pt") for s in range(arms[k]["seeds"]) if arms[k]["best"] is not None and (runs / f"{k}_lr{arms[k]['best']:g}_s{s}.pt").exists()]  # noqa: E731
    tests = [("unseen", a.unseen, files("own_unseen") + files("joint")[1:], 0), ("unseen_shuffled", a.unseen, files("joint")[:1], SHUFFLES), ("unseen_one_family", a.unseen, [f for i in range(len(a.practice)) for f in files(f"own_{i}")], 0)]
    tests += [(f"practice_{i}", h, files("joint") + files(f"own_{i}"), 0) for i, h in enumerate(a.practice)]
    left = list(tests)

    def score(card: Card) -> None:
        while True:
            with lock:
                if not left:
                    break
                name, host, fs, n = left.pop(0)
            if finished(runs / f"test_{name}.json"):
                continue
            fresh(card, [host])
            ok = any(card.ask(runs / f"test_{name}.log", ("test", *fs, "--hosts", host, "--out", str(runs / f"test_{name}.json"), "--shuffles", str(n), "--steady")) or card.close() for _ in range(2)) if fs else False
            say("scored" if ok else "FAILED test", name)
        card.close()
    w = [threading.Thread(target=score, args=(Card(i),)) for i in range(a.cards)]; [x.start() for x in w]; [x.join() for x in w]


def verdict(a: argparse.Namespace) -> None:
    out = Path(a.outs); arms, T = json.loads((out / "choice.json").read_text()), {}
    for f in sorted((out / "runs").glob("test_*.json")):
        for r in json.loads(f.read_text()).values():
            T.setdefault(r["host"], {})[r["file"]] = r
    unseen, practice = arms["own_unseen"]["hosts"][0].split("=")[0], [h.split("=")[0] for h in arms["joint"]["hosts"]]
    draws = np.random.default_rng(0); res = {"unseen": unseen, "practice": practice, "data": json.loads((out / "join.json").read_text()) if (out / "join.json").exists() else None, "closed": {}, "checks": {}}; share = lambda x: 100 * (1 - x[..., 0] / x[..., 1])  # noqa: E731

    def pick(host: str, start: str, end: str = "") -> list[dict]:
        return [r for k, r in sorted(T[host].items()) if k.startswith(start) and k.partition("|")[2] == end]
    ci = lambda x: [round(float(v), 2) for v in np.percentile(x, [2.5, 97.5])]  # noqa: E731
    ratios, boots = [], []
    need = [(unseen, k, e) for k in ("joint", "own_unseen", *(f"own_{i}" for i in range(len(practice)))) for e in ("", "steady")] + [(h, k, e) for i, h in enumerate(practice) for k in ("joint", f"own_{i}") for e in ("", "steady")]
    short = {f"{h}|{k}|{e}": n for h, k, e in need if (n := len(pick(h, k + "_", e)) if h in T else 0) != SEEDS}
    if (n := sum("|shuffle" in k for k in T.get(unseen, {}))) != 3 * SHUFFLES:
        short["shuffles"] = n
    if short:
        sys.exit(f"no verdict: files or scores are missing (found, of {SEEDS} seeds or {3 * SHUFFLES} shuffles): {short}")
    res["runs"] = {k: {x: v.get(x) for x in ("best", "tried", "failed", "still_at_the_end")} for k, v in arms.items()}
    P = sorted({r[0] for rows in T.values() for f in rows.values() for r in f["rows"]}); idx = draws.integers(0, len(P), (4000, len(P)))  # the same problems are drawn for every host and arm
    for host in [unseen, *practice]:
        home = "own_unseen" if host == unseen else f"own_{practice.index(host)}"
        sets = {"joint": pick(host, "joint_"), "own": pick(host, home + "_"), "joint_always_on": pick(host, "joint_", "steady"), "own_always_on": pick(host, home + "_", "steady")}
        sets |= {f"only_{h}": pick(host, f"own_{i}_") for i, h in enumerate(practice)} if host == unseen else {}
        x = {k: table(v, P) for k, v in sets.items() if v}; point = {k: float(share(v.sum(0))) for k, v in x.items()}; boot = {k: share(v[idx].sum(1)) for k, v in x.items()}
        res["closed"][host] = {k: {"closed": round(point[k], 2), "ci95": ci(boot[k]), "per_file": [r["closed"] for r in sets[k]]} for k in x} | {"plain_kl": sets["joint"][0]["kl_plain"]}
        r, b = 100 * point["joint"] / point["own"], 100 * boot["joint"] / boot["own"]; res["closed"][host]["joint_of_own"] = {"percent": round(r, 1), "ci95": ci(b)}
        if host == unseen:
            res["checks"]["unseen"] = {"percent": round(r, 1), "ci95": ci(b), "bar": 50, "pass": bool(r >= 50 and ci(boot["own"])[0] > 0), "bar_inside_interval": bool(ci(b)[0] < 50 < ci(b)[1])}
            top = max((k for k in x if k.startswith("only_")), key=point.get)  # the best one-family file is picked on these very problems: in its favour
            for name, other in (("better_than_one_family", top), ("better_than_always_on", "joint_always_on")):
                d = boot["joint"] - boot[other]; res["checks"][name] = {"against": other, "it_reaches_percent_of_joint": round(100 * point[other] / point["joint"], 1), "points": round(point["joint"] - point[other], 2), "ci95": ci(d), "pass": bool(ci(d)[0] > 0)}
        else:
            ratios.append(r); boots.append(b)
    m = float(np.mean(ratios)); res["checks"]["practice"] = {"percent": round(m, 1), "ci95": ci(np.mean(boots, 0)), "bar": 70, "pass": m >= 70, "each": dict(zip(practice, np.round(ratios, 1).tolist()))}
    fake = {k: r["closed"] for k, r in T[unseen].items() if "|shuffle" in k}
    if fake:
        res["checks"]["shuffled"] = {"best": max(fake.values()), "bar": 5, "pass": max(fake.values()) <= 5, "all": fake}
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("run"); p.set_defaults(go=run); p.add_argument("--practice", nargs="+", required=True); p.add_argument("--unseen", required=True); p.add_argument("--texts", required=True)
    p.add_argument("--out", required=True); p.add_argument("--cards", type=int, default=4); p.add_argument("--pass-tokens", type=int, default=3000); p.add_argument("--wide-tokens", type=int, default=4000)
    p = sub.add_parser("verdict"); p.set_defaults(go=verdict); p.add_argument("outs"); p.add_argument("--out", required=True)
    a = ap.parse_args(); a.go(a)


if __name__ == "__main__":
    main()
