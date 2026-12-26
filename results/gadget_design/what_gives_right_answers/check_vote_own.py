"""My own count of lane C's main table: one answer, vote of 12, gain where the plain vote (8 answers) is right or wrong, against the other 4 plain answers."""
import gzip, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path[:0] = [".", "scripts"]
from src.eval_harness.verifiers import extract_boxed
R = Path("results/step1_teacher_eval")
A = {"plain": "student_1.7b", "sharpen": "student_1.7b+c4_sharpen_s42", "shuffled": "student_1.7b+c4_shuffled_s42", "shift 37%": "student_1.7b+p4_n1024_e3_s42", "shift c4": "student_1.7b+c4_teacher_s42", "SFT": "student_1.7b+d4_n1024_e3_s42", "RAST": "rast_7b_1.7b_float16"}
norm = lambda s: None if s is None else re.sub(r"\\(left|right|,|;|!|text\{[^}]*\})|[\s$]|\\d(?=frac)|\.0+$", "", s.replace("dfrac", "frac").replace("tfrac", "frac"))
def load(a):
    ans, ok, T0 = [], [], None
    for T in ("0.0", "0.3", "0.5", "0.7"):
        f = next(iter(sorted((R / "generations").glob(f"{A[a]}__dev__simplerl__T{T}__s42*.json.gz"))))
        d = json.load(gzip.open(f, "rt"))["rows"]; g = json.loads((R / "grades_v2" / f.name.replace(".json.gz", ".json")).read_text()); assert [r["id"] for r in d] == g["ids"]
        if T == "0.0":
            T0 = np.array([np.mean(x) for x in g["grades"]]); continue
        ans.append([[norm(extract_boxed(s["text"])) for s in r["samples"]] for r in d]); ok.append(g["grades"])
    n = len(ans[0]); return [sum((a[i] for a in ans), []) for i in range(n)], [sum((list(map(float, o[i])) for o in ok), []) for i in range(n)], T0
def vote(a, o):  # share right in the largest group of equal answers; ties: mean of the tied groups
    c = Counter(x for x in a if x is not None)
    if not c: return 0.0
    m = max(c.values()); return float(np.mean([np.mean([r for x, r in zip(a, o) if x == k]) > 0.5 for k, v in c.items() if v == m]))
pa, po, p0 = load("plain"); rng = np.random.default_rng(1); N = len(pa); pick = rng.integers(0, N, (4000, N)); ci = lambda v: np.percentile(v[pick].mean(1), [2.5, 97.5]).round(1).tolist()
pv = np.array([vote(a, o) for a, o in zip(pa, po)])
right, rest = np.zeros((20, N)), np.zeros((20, N))
for k in range(20):
    for i in range(N):
        q = rng.permutation(len(pa[i])); right[k, i] = vote([pa[i][j] for j in q[:8]], [po[i][j] for j in q[:8]]) > 0.5; rest[k, i] = np.mean([po[i][j] for j in q[8:]])
print(N, "problems,", len(pa[0]), "answers each")
for a in A:
    x, o, z = load(a); one = np.array([np.mean(v) for v in o]); v = np.array([vote(b, c) for b, c in zip(x, o)])
    gr, gw = 100 * (right * (one - rest)).mean(0), 100 * ((1 - right) * (one - rest)).mean(0)
    print(f"{a:10s} T0 {100*z.mean():.1f} | one {100*one.mean():.1f} vote {100*v.mean():.1f} | where plain vote right {gr.mean():+.1f} {ci(gr)} wrong {gw.mean():+.1f} {ci(gw)} | one minus plain vote {100*(one-pv).mean():+.1f} {ci(100*(one-pv))}")
