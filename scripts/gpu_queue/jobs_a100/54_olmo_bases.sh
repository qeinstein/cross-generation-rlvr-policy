# plan step 13: does OLMo's RL gain show up under its own training prompt ("olmo"), and how long are its answers
# OLMo-3 needs 524 KB of KV cache per token, so only 10 to 15 answers run at once: drafting and saved rounds matter here
E="python scripts/eval_v2.py --suite dev --settings olmo:0.7 olmo:1.0 simplerl:0.7 simplerl:1.0 abel:0.7 abel:1.0 harness:0.7 harness:1.0 --arms base --max-tokens 16384 --then confirm --parts 4 --max-seqs 32"
# drafting (guessing repeated text) must not change results: compare it with a saved run first, else go without
cat > /content/validate.sh <<'V'
set -e
python -u scripts/eval_v2.py --model student_1.7b --suite confirm --settings simplerl:1.0 --arms base --n 4 --seed 43 --spec 16 --adaptive
python - <<'P'
import gzip, json, math, sys
sys.path[:0] = [".", "scripts"]
from src.eval_harness.math_grader_v2 import grade_v2
G = "results/step1_teacher_eval/generations/student_1.7b__confirm__simplerl__T1.0__s"
S = []
for s in (42, 43):
    d = json.load(gzip.open(f"{G}{s}.json.gz"))
    S.append({r["id"]: ([int(grade_v2(x["text"], r["gold"])) for x in r["samples"]], [x["n_tokens"] for x in r["samples"]]) for r in d["rows"]})
bad = 0
for k, name in ((0, "accuracy"), (1, "answer length")):
    m = lambda v: sum(v) / len(v)
    d = [m(S[1][i][k]) - m(S[0][i][k]) for i in S[0]]
    se = math.sqrt(sum((x - m(d)) ** 2 for x in d) / (len(d) - 1) / len(d))
    z = m(d) / se
    print(f"{name}: without {m([m(v[k]) for v in S[0].values()]):.4f}, with drafting minus without {m(d):+.4f}, z = {z:+.2f}")
    bad += abs(z) > 3
sys.exit(bad)
P
V
for m in rl_olmo_7b olmo_7b; do
  { bash /content/validate.sh && { $E --model $m --spec 16 --adaptive || $E --model $m --spec 8; }; } || $E --model $m
done
