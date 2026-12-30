"""Would more answers make the rule of step 1 bigger? (PREREGISTERED_NAMES.md, "What more answers would give")

  python scripts/names_curve.py DATA READER OUT.json [table|rule ...]

Fits on 1/8, 1/4, 1/2 and all of the fit problems and scores the choice problems only. The test problems are never scored here.
Below full size: two draws of problems, settings chosen on the first draw with seed 0. Every size gets the same number of updates.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import names_step1 as n1  # noqa: E402

SIZES, DRAWS = (1, 1 / 2, 1 / 4, 1 / 8), 2
GRID = {"k": (128, 512), "r": (64,), "lr": (3e-4, 1e-3, 3e-3), "drop": (0.2, 0.5, 0.8)}


def subset(D: n1.Data, share: float, draw: int) -> torch.Tensor:
    """Places of a random share of the fit problems. A smaller share of the same draw lies inside the bigger one."""
    lo, hi = n1.SPLITS["fit"]; names = np.unique(D.prompt[(D.prompt >= lo) & (D.prompt < hi)])
    keep = np.zeros(hi, bool); keep[np.random.default_rng(draw).permutation(names)[:round(len(names) * share)]] = True
    return torch.from_numpy(keep[D.prompt]).to(n1.DEV)[D.ans].nonzero()[:, 0]


def table(D: n1.Data) -> dict:
    """The two-word table, settings chosen on the choice problems as in step 1."""
    B = int(max(D.top.max(), D.l1.max(), D.l2.max())) + 1; levels = [n1.Level(D, c, B) for c in (torch.zeros_like(D.l1), D.l1, D.l2 * B + D.l1)]
    return max(({"choice": r["choice"], "t": t, "lam": r["lam"]} for t in n1.TEMPS for r in n1.fitted_tables(D, t, levels)[2:]), key=lambda r: r["choice"])


def main() -> None:
    t0 = time.time(); D = n1.Data(sys.argv[1], sys.argv[2]); out, todo = Path(sys.argv[3]), sys.argv[4:] or ["table", "rule"]; res, chosen, epochs = [], {}, n1.EPOCHS

    def note(**r) -> None:
        res.append(r); out.write_text(json.dumps(res, indent=1)); print(f"{time.time() - t0:.0f}s", json.dumps(r), flush=True)

    whole = D.rows["fit"]; assert torch.equal(whole, subset(D, 1, 0))
    for arm, share, draw in itertools.product(todo, SIZES, range(DRAWS)):
        if share == 1 and draw:
            continue
        D.rows["fit"] = subset(D, share, draw); n = len(D.rows["fit"]); n1.EPOCHS = round(epochs * len(whole) / n)
        if arm == "table":
            note(arm=arm, share=share, draw=draw, places=n, **table(D)); continue
        if draw == 0:
            runs = [n1.train(D, 0, **dict(zip(GRID, v)))[1] for v in itertools.product(*GRID.values())]
            chosen[share] = max(runs, key=lambda r: r["choice"])
        s = {k: chosen[share][k] for k in GRID}
        for seed in (0, 1, 2):
            info = chosen[share] if draw == 0 and seed == 0 else n1.train(D, seed, **s)[1]
            note(arm=arm, share=share, draw=draw, places=n, **info)
    D.rows["fit"], n1.EPOCHS = whole, epochs
    for arm in todo:
        print("CURVE", arm, {s: round(float(np.mean([r["choice"] for r in res if r["arm"] == arm and r["share"] == s])), 2) for s in SIZES}, flush=True)


if __name__ == "__main__":
    main()
