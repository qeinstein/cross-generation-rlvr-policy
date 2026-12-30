"""The comparison of exercises between two models must say "nothing in common" when there is nothing, although both meet the same exercises in the same order."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent.parent / "scripts")]
import practice as pr  # noqa: E402
import practice_shared as ps  # noqa: E402

P = {k: [{"q": f"{k}{i}", "a": "1"} for i in range(1024)] for k in ("easy", "hard")}


def fake(shared: float, own: int, gain=None) -> list[dict]:
    """A model whose difficulties are `shared` in common; it gets better with the steps, easy ones are easier; gain: extra progress of single exercises."""
    c, r = np.random.default_rng(7), np.random.default_rng(own); at = {(k, x["q"]): i for i, (k, x) in enumerate((k, x) for k in ("easy", "hard") for x in P[k])}; d = 2 * (np.sqrt(shared) * c.normal(size=2048) + np.sqrt(1 - shared) * r.normal(size=2048)); out = []
    for t in range(100):
        i = np.array([at[e["kind"], e["q"]] for e in pr.draw(P, t, 64)]); z = d[i] + np.where(i < 1024, 1.0, -1.5) + 2.5 * t / 100 + (0 if gain is None else gain[i] * t / 64); out.append({"step": t + 1, "each": r.binomial(8, 1 / (1 + np.exp(-z))).tolist()})
    return out


def test_nothing_in_common():
    r = ps.compare(P, [fake(0, 1), fake(0, 2)], draws=200); assert all(abs(r[k]["alike"]) < .08 for k in ("(a) level", "(b) mixed", "(c) progress")) and r["choosing exercises for another model"] == "dead" and r["exercises met three times"] == 2048


def test_same_difficulties_but_no_shared_progress():
    r = ps.compare(P, [fake(1, 1), fake(1, 2)], draws=200); assert r["(a) level"]["alike"] > .5 and r["(b) mixed"]["alike"] > .3 and abs(r["(c) progress"]["alike"]) < .08 and r["choosing exercises for another model"] == "worth a test"


def test_shared_progress_is_seen():
    g = 2.5 * np.random.default_rng(3).normal(size=2048); r = ps.compare(P, [fake(0, 1, g), fake(0, 2, g)], draws=200); assert r["(c) progress"]["alike"] > .1
