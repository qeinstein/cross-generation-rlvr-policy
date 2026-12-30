"""Held-out scores without the need for a box, for pairs whose teacher never writes one. Same rule for every arm.

  python scripts/lenient_table.py BASE ARM ...     file-name starts, e.g. student_1.7b student_1.7b+ll_port_s42

An answer counts by its last \\boxed{}, or without one by its stated answer or last number. The boxed score stands beside it.
Differences from BASE and between arms are paired over problems, at each arm's best temperature and over all five.
"""
import glob
import gzip
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import analyze_v2 as az  # noqa: E402

STYLE = os.environ.get("STYLE", "simplerl")  # STYLE=abel for a Llama student


def one(f: str):
    rows = json.load(gzip.open(f))["rows"]
    texts = [(s, r["gold"]) for r in rows for s in r["samples"]]
    n = len(rows[0]["samples"])
    a = np.array([[az.grade(s["text"], g, p) for s, g in texts] for p in ("abel", "simplerl")], float).reshape(2, len(rows), n).mean(-1)
    return [r["id"] for r in rows], a, np.mean([s["finish"] == "length" for s, _ in texts]), np.mean(["\\boxed" in s["text"] for s, _ in texts])


def main() -> None:
    files = {a: sorted(glob.glob(str(az.audit.OUT_DIR / "generations" / f"{a}__dev__{STYLE}__T*.json.gz"))) for a in sys.argv[1:]}
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        got = dict(zip([f for v in files.values() for f in v], ex.map(one, [f for v in files.values() for f in v])))
    ids, best, mean = None, {}, {}
    for a, v in files.items():
        by_t: dict = {}
        for f in v:
            i, m, cut, box = got[f]
            ids = ids or i
            assert i == ids
            by_t[re.search(r"__T([\d.]+)__", f)[1]] = m, cut, box
        t = max(by_t, key=lambda x: by_t[x][0][0].mean())
        best[a], mean[a] = by_t[t][0][0], np.mean([x[0][0] for x in by_t.values()], 0)
        print(f"{a:32s} best {100 * best[a].mean():.1f} (T={t})  mean {100 * mean[a].mean():.1f}  |", "  ".join(
            f"T{x} {100 * m[0].mean():.1f} (boxed rule {100 * m[1].mean():.1f}, cut {100 * c:.0f}%, with box {100 * b:.0f}%)" for x, (m, c, b) in sorted(by_t.items())))
    idx = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))
    names = list(files)
    for k, a in enumerate(names[1:], 1):
        for b in names[:k]:
            for what, m in (("best", best), ("mean", mean)):
                d = m[a] - m[b]
                lo, hi = np.percentile(100 * d[idx].mean(1), [2.5, 97.5])
                print(f"{a} - {b} ({what}): {100 * d.mean():+.1f} [{lo:.1f}, {hi:.1f}]")


if __name__ == "__main__":
    main()
