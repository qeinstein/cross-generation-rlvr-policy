"""What could a carried judge of right and wrong add to the host's own vote? Real answers of the plain Qwen3-1.7B (300 development problems, 8 of its 12 answers), judge scores drawn at a given AUC.
'per answer': the judge errs independently on every answer (best case, groups average it away). 'per result': it errs the same way on answers with the same final result (a wrong result looks convincing each time).
The weight between vote and judge is the best one in hindsight, so every number is a ceiling. PICKING the answer; training it into the model can only lose from there."""
import gzip, json, sys
from pathlib import Path
from statistics import NormalDist
import numpy as np
sys.path[:0] = [".", "scripts"]
from votes import groups
from src.eval_harness.verifiers import extract_boxed
R = Path("results/step1_teacher_eval"); box, ok = None, None
for T in ("0.3", "0.5", "0.7"):
    f = next(iter(sorted((R / "generations").glob(f"student_1.7b__dev__simplerl__T{T}__s42*.json.gz")))); d = json.load(gzip.open(f, "rt"))["rows"]; g = json.loads((R / "grades_v2" / f.name.replace(".json.gz", ".json")).read_text()); assert [r["id"] for r in d] == g["ids"]
    b = [[extract_boxed(s["text"]) for s in r["samples"]] for r in d]; box = b if box is None else [x + y for x, y in zip(box, b)]; ok = [list(x) for x in g["grades"]] if ok is None else [x + list(y) for x, y in zip(ok, g["grades"])]
rng = np.random.default_rng(0); P = []
for rep in range(8):
    for b, o in zip(box, ok):
        k = rng.permutation(12)[:8]; g = groups([b[i] for i in k]); P.append([(len(x) / 8, float(np.mean([o[k[i]] for i in x]) > 0.5), len(x)) for x in g])
n = len(P); split = [i for i, g in enumerate(P) if len(g) > 1]; print(f"{len(box)} problems; more than one result among 8 answers: {100 * len(split) / n:.0f}%")
def right(score):  # share of problems whose best-scored result is right; ties are shared
    t = 0.0
    for g, s in zip(P, score):
        if g: s = np.asarray(s); m = s >= s.max() - 1e-9; t += np.mean([x[1] for x, y in zip(g, m) if y])
    return 100 * t / n
v = right([[x[0] for x in g] for g in P]); top = right([[x[1] for x in g] for g in P]); print(f"vote {v:.1f}   perfect judge {top:.1f}   room {top - v:.1f}"); out = {"vote": v, "perfect": top}
for auc in (0.60, 0.65, 0.70, 0.78, 0.85, 0.90):
    d = 2 ** 0.5 * NormalDist().inv_cdf(auc); row = {}
    for kind in ("per answer", "per result"):
        best = -9
        for w in (0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
            acc = [right([[x[0] + w * (d * x[1] + r.standard_normal() / (x[2] ** 0.5 if kind == "per answer" else 1)) for x in g] for g in P]) for r in (np.random.default_rng(s) for s in range(4))]; best = max(best, float(np.mean(acc)) - v)
        row[kind] = round(best, 1)
    out[auc] = row; print(f"judge AUC {auc:.2f}: adds at most", row, flush=True)
json.dump(out, open(Path.home() / ".cache/rlvr_tmp/check_a/judge_room.json", "w"), indent=1)
