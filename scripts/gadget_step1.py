"""Step 1 of PREREGISTERED_GADGET.md on one rented machine: every arm's grid, the choice, then one test of the chosen runs.

  python scripts/gadget_step1.py HOST=FOLDER --texts T64.json T128.json --out OUT --per-gpu 1

Runs share the cards through a queue. An arm whose best learning rate is at the end of its grid gets one more value on that side,
again if the new one is best, at most twice. The test problems are scored once, after every grid is closed.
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

HERE = Path(__file__).resolve().parent
CMD = shlex.split(os.environ.get("GADGET_CMD", f"{sys.executable} {HERE / 'gadget.py'}"))
GRID = {"lora": [1e-3, 2e-3, 4e-3], "free": [3e-3, 1e-2, 3e-2], "layer": [3e-3, 1e-2, 3e-2], "words": [3e-3, 1e-2, 3e-2], "words2048": [3e-3, 1e-2, 3e-2]}
MORE = 2


def step_beyond(tried: dict[float, float]) -> float | None:
    """The next learning rate if the best one is at an end of the grid, else None."""
    x = sorted(tried); best = max(x, key=lambda v: tried[v])
    if best == x[0]:
        return float(f"{x[0] * x[0] / x[1]:.2g}")
    if best == x[-1]:
        return float(f"{x[-1] * x[-1] / x[-2]:.2g}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("host"); ap.add_argument("--texts", nargs=2, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--gpus", type=int, required=True); ap.add_argument("--per-gpu", type=int, default=1)
    a = ap.parse_args()
    out, t0 = Path(a.out), time.time(); (out / "runs").mkdir(parents=True, exist_ok=True)
    say = lambda *x: print(f"[{time.time() - t0:.0f}s]", *x, flush=True)  # noqa: E731

    def run(gpu: int, log: str, *args: str) -> int:
        with open(out / "runs" / f"{log}.log", "w") as f:
            return subprocess.run([*CMD, *args], stdout=f, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)}).returncode

    if run(0, "prepare", "prepare", a.host):
        say("FAILED prepare"); print("ALLDONE", flush=True); sys.exit(1)
    say((out / "runs" / "prepare.log").read_text().strip().splitlines()[-1])

    todo: queue.Queue = queue.Queue(); lock = threading.Lock()
    tried: dict[str, dict[float, float]] = {k: {} for k in GRID}
    left, extra, failed = {k: len(v) for k, v in GRID.items()}, dict.fromkeys(GRID, 0), []
    for i in range(max(map(len, GRID.values()))):
        for arm, lrs in GRID.items():
            if i < len(lrs):
                todo.put((arm, lrs[i]))

    def work(gpu: int) -> None:
        while any(left.values()):
            try:
                arm, lr = todo.get(timeout=1)
            except queue.Empty:
                continue
            name = f"{arm}_lr{lr:g}"
            texts = a.texts[arm == "words2048"]
            bad = run(gpu, name, "fit", "--arm", "words" if arm == "words2048" else arm, "--hosts", a.host, "--texts", texts, "--lr", str(lr), "--out", str(out / "runs" / name))
            with lock:
                if bad:
                    failed.append(name); say("FAILED", name)
                else:
                    r = json.loads((out / "runs" / f"{name}.json").read_text())
                    tried[arm][lr] = next(iter(r["choice"].values())); say(f"{name} card {gpu}: choice {tried[arm][lr]:.2f}%, {r['train_seconds']}s of training")
                if left[arm] == 1 and len(tried[arm]) > 1 and extra[arm] < MORE and (lr := step_beyond(tried[arm])) is not None:
                    extra[arm] += 1; todo.put((arm, lr)); say(f"{arm}: best at the end of the grid, adding {lr:g}")
                else:
                    left[arm] -= 1

    workers = [threading.Thread(target=work, args=(g,)) for _ in range(a.per_gpu) for g in range(a.gpus)]
    [w.start() for w in workers]; [w.join() for w in workers]
    best = {arm: max(t, key=t.get) for arm, t in tried.items() if t}
    edge = [arm for arm, t in tried.items() if len(t) > 1 and step_beyond(t) is not None]
    (out / "choice.json").write_text(json.dumps({"tried": tried, "best": best, "still_at_the_end": edge, "failed": failed}, indent=1))
    say("CHOSEN", json.dumps(best), "still at the end of the grid:", edge, "failed:", failed)
    files = [str(out / "runs" / f"{arm}_lr{lr:g}.pt") for arm, lr in best.items()]
    if run(0, "test", "test", *files, "--hosts", a.host, "--out", str(out / "test.json")):
        say("FAILED test")
    for line in (out / "runs" / "test.log").read_text().splitlines():
        if line.startswith("TEST"):
            say(line)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
