"""Do the same exercises teach different models? (PREREGISTERED_PRACTICE.md, run 2, second question)

  python scripts/practice_shared.py PACK.json.gz A/log.json B/log.json

log.json holds, for every step, the right tries (of 8) of each exercise in the order of practice.draw(). (b) decides, (a) and (c) are only printed."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import practice as pr  # noqa: E402

TRIES, GROUP = 8, 8


def meetings(P: dict, log: list[dict], per_step: int) -> tuple[np.ndarray, np.ndarray]:
    """(exercises, 3) right tries at the first three meetings (nan if there was none) and the steps of these meetings. Easy ones first."""
    at = {(k, x["q"]): i for i, (k, x) in enumerate((k, x) for k in ("easy", "hard") for x in P[k])}; assert len(at) == len(P["easy"]) + len(P["hard"]), "an exercise stands twice in the file"
    right, step, seen = np.full((len(at), 3), np.nan), np.zeros((len(at), 3), int), np.zeros(len(at), int)
    for t, x in enumerate(log):
        assert x["step"] == t + 1
        for e, k in zip(pr.draw(P, t, per_step), x["each"], strict=True):
            i = at[e["kind"], e["q"]]
            if seen[i] < 3:
                right[i, seen[i]], step[i, seen[i]] = k, t
            seen[i] += 1
    return right, step


def centred(v: np.ndarray, kind: np.ndarray, step: np.ndarray) -> np.ndarray:
    """v minus the mean of the same kind in the same group of 8 steps: both models met the exercises in the same order, which alone would make them look alike."""
    out, g = v.astype(float).copy(), kind * 1000 + step // GROUP
    for x in np.unique(g):
        out[g == x] -= np.nanmean(v[g == x])
    return out


def progress(k1: np.ndarray, k3: np.ndarray, kind: np.ndarray, step: np.ndarray) -> np.ndarray:
    """k3 minus what is expected from k1 + k3 with one common rise per kind and group of steps. Given the sum, the exercise's own difficulty drops out (Rasch model)."""
    x = np.arange(TRIES + 1); s, g, out = (k1 + k3).astype(int), kind * 1000 + step // GROUP, np.zeros(len(k1)); table = np.log(np.array([[max(math.comb(TRIES, i) * (math.comb(TRIES, n - i) if n >= i else 0), 1e-300) for i in x] for n in range(2 * TRIES + 1)], float))

    def expect(m, rise):
        z = table[s[m]] + rise * x[None]; z = np.exp(z - z.max(1, keepdims=True)); return z @ x / z.sum(1)
    for h in np.unique(g):
        m, lo, hi = g == h, -12.0, 12.0
        for _ in range(40):  # the expected sum grows with the rise
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if expect(m, mid).sum() < k3[m].sum() else (lo, mid)
        out[m] = k3[m] - expect(m, (lo + hi) / 2)
    return out


def compare(P: dict, logs: list[list[dict]], per_step: int = 64, draws: int = 1000) -> dict:
    kind = np.repeat([0, 1], [len(P["easy"]), len(P["hard"])]); R, steps = zip(*(meetings(P, x, per_step) for x in logs), strict=True); assert (steps[0] == steps[1]).all(); st = steps[0]; ok = ~np.isnan(R[0] + R[1]).any(1); kind, st, R = kind[ok], st[ok], [r[ok] for r in R]
    val = {"(a) level": [centred(r[:, 0], kind, st[:, 0]) for r in R], "(b) mixed": [sum(centred((r[:, j] > 0) & (r[:, j] < TRIES), kind, st[:, j]) for j in range(3)) for r in R], "(c) progress": [progress(r[:, 0], r[:, 2], kind, st[:, 0]) for r in R]}
    rng, out = np.random.default_rng(0), {"exercises met three times": int(ok.sum()), "mixed share": [round(100 * float(((r > 0) & (r < TRIES)).mean()), 1) for r in R]}
    for name, (x, y) in val.items():
        c = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
        chance = []
        for _ in range(draws):
            z = y.copy()
            for k in (0, 1):
                z[kind == k] = rng.permutation(y[kind == k])
            chance.append(c(x, z))
        out[name] = {"alike": round(c(x, y), 3), "chance, 97.5% point": round(float(np.quantile(chance, .975)), 3), "easy, hard": [round(c(x[kind == k], y[kind == k]), 3) for k in (0, 1)]}
    b = out["(b) mixed"]["alike"]; out["choosing exercises for another model"] = "dead" if b < .15 else "worth a test" if b >= .30 else "undecided, no build before the 8B runs"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pack"); ap.add_argument("logs", nargs=2); a = ap.parse_args()
    logs = [json.loads(Path(f).read_text()) for f in a.logs]; n = min(map(len, logs)); print(json.dumps(compare(pr.load(Path(a.pack)), [x[:n] for x in logs]), indent=1))
