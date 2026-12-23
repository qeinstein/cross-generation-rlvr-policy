"""Scores on held-out problems that were, and were not, in the RL teacher's own training data (hkust-nlp/SimpleRL-Zoo-Data).

  python scripts/seen_split.py student_1.7b student_1.7b+p4_n1024_e3_s42 ...     file-name starts; boxed grading, mean over temperatures
"""
import glob
import gzip
import io
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import analyze_v2 as az  # noqa: E402

DATA = "https://huggingface.co/datasets/hkust-nlp/SimpleRL-Zoo-Data/resolve/main/simplelr_qwen_level3to5/train.parquet"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def one(f: str):
    rows = json.load(gzip.open(f))["rows"]
    return [r["id"] for r in rows], [r["problem"] for r in rows], [np.mean([az.grade(s["text"], r["gold"], "simplerl") for s in r["samples"]]) for r in rows]


def main() -> None:
    import pyarrow.parquet as pq

    train = pq.read_table(io.BytesIO(urllib.request.urlopen(DATA, timeout=60).read()), columns=["question"]).to_pylist()
    blob = "\n".join(norm(r["question"]) for r in train)
    files = {a: sorted(glob.glob(str(az.audit.OUT_DIR / "generations" / f"{a}__dev__simplerl__T*.json.gz"))) for a in sys.argv[1:]}
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1), mp_context=get_context("spawn")) as ex:
        got = dict(zip([f for v in files.values() for f in v], ex.map(one, [f for v in files.values() for f in v])))
    ids, probs, _ = next(iter(got.values()))
    seen = np.array([norm(p) in blob for p in probs])
    print(f"{seen.sum()} of {len(seen)} problems are in the teacher's RL training data")
    base, rng, out = None, np.random.default_rng(0), {}
    for a, v in files.items():
        assert v and all(got[f][0] == ids for f in v), a
        m = np.array([got[f][2] for f in v], float)
        out[a] = m[m.mean(1).argmax()], m.mean(0)
        base = base or a
        for what, x, b in zip(("best T", "mean T"), out[a], out[base]):
            line = []
            for name, k in (("seen", np.flatnonzero(seen)), ("not seen", np.flatnonzero(~seen))):
                d = (x - b)[k]
                lo, hi = np.percentile(100 * d[rng.integers(0, len(k), (10000, len(k)))].mean(1), [2.5, 97.5])
                line.append(f"{name} {100 * x[k].mean():5.1f} (gain {100 * d.mean():+5.1f} [{lo:.1f}, {hi:.1f}])")
            print(f"{a:34s} {what} ({len(v)} T) | " + " | ".join(line))


if __name__ == "__main__":
    main()
