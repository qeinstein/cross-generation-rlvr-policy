#!/usr/bin/env python3
"""Does float16 (Kaggle T4) give the same scores as bf16 (Colab)? Rule fixed 2026-12-22, before any float16 score was seen.

  python scripts/float16_check.py results/step1_teacher_eval results/step1_teacher_eval_t4

For each model, over all settings listed below (paired by problem, averaged over settings), float16 agrees if
  1. the 90% bootstrap interval of the accuracy difference lies within +-3 points,
  2. the 99.7% bootstrap interval of the difference in cut-off answers contains zero, and
  3. answers with "!!!!!!!!" (what vLLM prints for NaN) are at most 0.1 points more common than in bf16.
Both models must agree; otherwise the 1.5B part of plan step 20b runs on Colab in bf16.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from analyze_v2 import grade  # noqa: E402

RUNS = {"student_1.7b": ("confirm", ("simplerl__T1.0", "harness__T0.7")),
        "q25_1.5b": ("dev", ("simplerl__T0.7", "simplerl__T1.0", "abel__T0.7", "abel__T1.0"))}


def load(root: Path, name: str, dtype: str) -> tuple[list[str], np.ndarray]:
    """(problems, 3): share of right answers, of cut-off answers, and of answers with a row of exclamation marks."""
    with gzip.open(root / "generations" / f"{name}__s42.json.gz", "rt", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("dtype", "bfloat16") != dtype or d["n"] != 4 or d["max_tokens"] != 4096:
        sys.exit(f"{root}/{name}: not a {dtype} run with 4 samples and 4,096 tokens")
    return [r["id"] for r in d["rows"]], np.array([np.mean([
        (grade(s["text"], r["gold"], d["prompt"]), s["finish"] == "length", "!" * 8 in s["text"]) for s in r["samples"]], 0)
        for r in d["rows"]], float)


def main() -> None:
    bf16, f16 = map(Path, sys.argv[1:3])
    report = {}
    for model, (suite, settings) in RUNS.items():
        a, b = [], []
        for s in settings:
            (ia, xa), (ib, xb) = load(bf16, f"{model}__{suite}__{s}", "bfloat16"), load(f16, f"{model}__{suite}__{s}", "float16")
            if ia != ib:
                sys.exit(f"{model} {s}: different problems")
            a.append(xa), b.append(xb)
        d = 100 * (np.mean(b, 0) - np.mean(a, 0))
        boot = d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1)
        acc, cut = np.percentile(boot[:, 0], [5, 95]), np.percentile(boot[:, 1], [0.15, 99.85])
        ok = [bool(acc[0] > -3 and acc[1] < 3), bool(cut[0] <= 0 <= cut[1]), bool(d[:, 2].mean() <= 0.1)]
        report[model] = {"agrees": all(ok), "accuracy, cut-off, exclamation marks ok": ok,
                         "accuracy bf16/float16": [round(100 * float(np.mean(x, 0)[:, 0].mean()), 1) for x in (a, b)],
                         "difference": [round(float(v), 2) for v in d.mean(0)], "accuracy ci90": [round(float(v), 2) for v in acc],
                         "cut-off ci99.7": [round(float(v), 2) for v in cut],
                         "by setting": {s: round(100 * float((y - x)[:, 0].mean()), 1) for s, x, y in zip(settings, a, b)}}
    report["float16 can be used"] = all(r["agrees"] for r in report.values())
    (f16 / "float16_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
