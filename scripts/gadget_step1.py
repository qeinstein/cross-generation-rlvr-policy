"""Step 1 of PREREGISTERED_GADGET.md.

  python scripts/gadget_step1.py run HOST=FOLDER --texts T64.json T128.json --out OUT --gpus 2 [--arms lora free]   # on a rented machine
  python scripts/gadget_step1.py verdict OUT ... --out VERDICT.json                                                  # anywhere, from all machines' OUT

For every arm: the learning rates of its grid with seed 0; one more value, at most twice, while the best one is at an end of the grid; the best
one again with seeds 1 and 2; then every one of the three files is scored once on the test problems. Learning rates are compared on the choice
problems only. Every card has one `gadget.py serve` process that keeps the model in memory and takes work from a common queue. A run that breaks
is repeated once in a fresh process.
"""
import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CMD = shlex.split(os.environ.get("GADGET_CMD", f"{sys.executable} {HERE / 'gadget.py'}"))
GRID = {"lora": [1e-3, 2e-3, 4e-3, 8e-3], "free": [1e-4, 3e-4, 1e-3, 3e-3], **dict.fromkeys(("layer", "words", "words2048"), [3e-4, 1e-3, 3e-3, 1e-2])}
MORE, SEEDS, SHUFFLES = 2, 3, 3


def step_beyond(tried: dict[float, float]) -> float | None:
    """The next learning rate if the best one is at an end of the grid, else None."""
    x = sorted(tried); best = max(x, key=lambda v: tried[v])
    if len(x) < 2 or best not in (x[0], x[-1]):
        return None
    return float(f"{x[0] * x[0] / x[1]:.2g}" if best == x[0] else f"{x[-1] * x[-1] / x[-2]:.2g}")


class Card:
    """A long-lived gadget.py process on one card."""

    def __init__(self, gpu: int):
        self.gpu, self.proc = gpu, None

    def ask(self, log: Path, args: tuple[str, ...]) -> bool:
        """Does one piece of work and copies what it prints. True when it finished well."""
        if self.proc is None:
            self.proc = subprocess.Popen([*CMD, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                         env=os.environ | {"CUDA_VISIBLE_DEVICES": str(self.gpu)})
        with open(log, "a") as f:
            try:
                self.proc.stdin.write(json.dumps(args) + "\n"); self.proc.stdin.flush()
                for line in self.proc.stdout:
                    if line.startswith("SERVED"):
                        return line.split()[1] == "0"
                    f.write(line); f.flush()
            except OSError:
                pass
        return False  # the process is gone

    def close(self) -> None:
        if self.proc is not None:
            self.proc.kill(); self.proc.wait(); self.proc = None


def run(a: argparse.Namespace) -> None:
    out, t0 = Path(a.out), time.time(); runs = out / "runs"; runs.mkdir(parents=True, exist_ok=True)
    say = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)  # noqa: E731
    cards = [Card(g) for g in range(a.gpus)]
    if not cards[0].ask(runs / "prepare.log", ("prepare", a.host)):
        cards[0].close(); say("FAILED prepare\n" + (runs / "prepare.log").read_text()[-1500:]); sys.exit(1)
    say(*[x for x in (runs / "prepare.log").read_text().splitlines() if x.startswith(("PREPARED", "NOISE"))])

    todo: queue.Queue = queue.Queue(); lock = threading.Lock()
    arms = {k: {"tried": {}, "failed": [], "extra": 0, "stage": "grid", "open": 0, "best": None} for k in a.arms}

    def put(arm: str, kind: str, lr: float, seed: int) -> None:
        arms[arm]["open"] += 1; todo.put((arm, kind, lr, seed))

    def job(arm: str, kind: str, lr: float, seed: int) -> tuple[str, tuple[str, ...]]:
        name = f"{arm}_lr{lr:g}_s{seed}"
        if kind == "fit":
            return name, ("fit", "--arm", "words" if arm == "words2048" else arm, "--hosts", a.host, "--texts", a.texts[arm == "words2048"], "--lr", str(lr),
                          "--seed", str(seed), "--out", str(runs / name))
        return f"test_{name}", ("test", str(runs / f"{name}.pt"), "--hosts", a.host, "--out", str(runs / f"test_{name}.json"),
                                "--shuffles", str(SHUFFLES if seed == 0 and arm.startswith("words") else 0))

    def after(arm: str) -> None:
        """All open work of this arm is done: what comes next."""
        s = arms[arm]
        if s["stage"] == "grid" and s["tried"]:
            more = step_beyond(s["tried"])
            if more is not None and s["extra"] < MORE:
                s["extra"] += 1; say(f"{arm}: best at the end of the grid, adding {more:g}"); put(arm, "fit", more, 0); return
            s["best"] = max(s["tried"], key=s["tried"].get); s["stage"] = "seeds"; s["still_at_the_end"] = more is not None
            say(f"{arm}: chose {s['best']:g}", "(still at the end of the grid)" if more is not None else "")
            for seed in range(1, SEEDS):
                put(arm, "fit", s["best"], seed)
        elif s["stage"] == "seeds":
            s["stage"] = "test"
            for seed in range(SEEDS):
                if (runs / f"{arm}_lr{s['best']:g}_s{seed}.pt").exists():
                    put(arm, "test", s["best"], seed)
        else:
            s["stage"] = "done"
        (out / "choice.json").write_text(json.dumps(arms, indent=1))

    def work(card: Card) -> None:
        while any(s["stage"] != "done" for s in arms.values()):
            try:
                arm, kind, lr, seed = todo.get(timeout=1)
            except queue.Empty:
                continue
            name, args = job(arm, kind, lr, seed); ok = False
            for attempt in range(2):
                try:
                    ok = card.ask(runs / f"{name}.log", args)
                    r = json.loads((runs / f"{name}.json").read_text()) if ok else None
                except Exception as e:  # noqa: BLE001  a missing or broken file counts as a failed run, the queue goes on
                    ok = False; say(name, repr(e))
                if ok:
                    break
                card.close(); say("broke:", name, "attempt", attempt + 1)
            with lock:
                s = arms[arm]
                if not ok:
                    s["failed"].append(name)
                elif kind == "fit":
                    c, seen = (next(iter(r[k].values())) for k in ("choice", "seen"))
                    if seed == 0:
                        s["tried"][lr] = c
                    say(f"{name} card {card.gpu}: choice {c:.2f}%, seen {seen:.2f}%, {r['train_seconds']}s of training")
                else:
                    say("scored", name, "on card", card.gpu)
                s["open"] -= 1
                if s["open"] == 0:
                    after(arm)
        card.close()

    with lock:
        for i in range(max(len(GRID[k]) for k in arms)):
            for arm in arms:
                if i < len(GRID[arm]):
                    put(arm, "fit", GRID[arm][i], 0)
    workers = [threading.Thread(target=work, args=(c,)) for c in cards]
    [w.start() for w in workers]; [w.join() for w in workers]
    (out / "choice.json").write_text(json.dumps(arms, indent=1)); say("failed runs:", [x for s in arms.values() for x in s["failed"]])


def table(files: list[dict], problems: list[int]) -> np.ndarray:
    """[problems, 2]: KL with the nudge and KL of the plain host, summed over answers and files (seeds)."""
    x, at = np.zeros((len(problems), 2)), {p: i for i, p in enumerate(problems)}
    for f in files:
        for p, k, k0, _ in f["rows"]:
            x[at[p]] += k, k0
    return x


def verdict(a: argparse.Namespace) -> None:
    arms, tests = {}, {}
    for d in map(Path, a.outs):
        arms |= json.loads((d / "choice.json").read_text())
        for f in sorted((d / "runs").glob("test_*.json")):
            for r in json.loads(f.read_text()).values():
                tests[r["file"]] = r
    real = {arm: [tests[f] for s in range(SEEDS) if (f := f"{arm}_lr{v['best']:g}_s{s}") in tests] for arm, v in arms.items() if v["best"] is not None}
    problems = sorted({r[0] for r in next(iter(real.values()))[0]["rows"]}); T = {k: table(v, problems) for k, v in real.items() if v}
    draw = np.random.default_rng(0).integers(0, len(problems), (4000, len(problems)))
    share = lambda x: 100 * (1 - x[..., 0] / x[..., 1])  # noqa: E731
    point, boot = {k: float(share(x.sum(0))) for k, x in T.items()}, {k: share(x[draw].sum(1)) for k, x in T.items()}
    ci = lambda x: [round(float(v), 2) for v in np.percentile(x, [2.5, 97.5])]  # noqa: E731
    choice = {k: max(v["tried"].values()) for k, v in arms.items() if v["tried"]}
    res = {"arms": {k: {"closed": round(point[k], 2), "ci95": ci(boot[k]), "per_seed": [r["closed"] for r in real[k]], "lr": arms[k]["best"], "choice": choice[k],
                        "at_the_end_of_the_grid": arms[k].get("still_at_the_end"), "failed": arms[k]["failed"]} for k in T}, "checks": {}}

    def ratio(name: str, x: str, y: str, bar: float | None) -> None:
        r, c = 100 * point[x] / point[y], ci(100 * boot[x] / boot[y])
        res["checks"][name] = {"what": f"{x} / {y}", "percent": round(r, 1), "ci95": c} | ({} if bar is None else {"bar": bar, "pass": r >= bar, "bar_inside_interval": c[0] < bar < c[1]})
    of = lambda ks: max((k for k in ks if k in T), key=choice.get, default=None)  # picked on the choice problems  # noqa: E731
    top, word = of(("free", "layer")), of(("words", "words2048"))
    if top and "lora" in T:
        ratio("place", top, "lora", 90)
    if top and word:
        ratio("words", word, top, 80)
    if word and "lora" in T:
        ratio("words_against_the_old_adapter", word, "lora", None)
    fake = {k: r["closed"] for k, r in tests.items() if "|shuffle" in k}
    if fake:
        best = max(fake, key=fake.get); res["checks"]["shuffled"] = {"best": best, "closed": fake[best], "bar": 5, "pass": fake[best] <= 5, "all": fake}
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(required=True)
    p = sub.add_parser("run"); p.set_defaults(go=run); p.add_argument("host"); p.add_argument("--texts", nargs=2, required=True); p.add_argument("--out", required=True)
    p.add_argument("--gpus", type=int, required=True); p.add_argument("--arms", nargs="+", choices=list(GRID), default=list(GRID))
    p = sub.add_parser("verdict"); p.set_defaults(go=verdict); p.add_argument("outs", nargs="+"); p.add_argument("--out", required=True)
    a = ap.parse_args(); a.go(a)


if __name__ == "__main__":
    main()
