# plan step 18: is the code teacher really better than its own base, and where does the student start
G=""; for p in code_chat code_completion; do for t in 0 0.3 0.5 0.7 1.0; do G="$G $p:$t"; done; done
for m in rl_code_7b code_7b student_1.7b; do python scripts/eval_v2.py --model $m --suite code_dev --settings $G --arms base --then humaneval mbpp lcb; done
# running the answers only needs the CPU: do it beside the next job
cat > /content/refcheck.py <<'P'
import sys; sys.path[:0] = [".", "scripts"]
from datasets import load_dataset
from src.eval_harness import code_suites as cs
refs = {"humaneval": {r["task_id"]: r["prompt"] + r["canonical_solution"] for r in load_dataset("evalplus/humanevalplus", split="test")},
        "mbpp": {str(r["task_id"]): r["code"] for r in load_dataset("evalplus/mbppplus", split="test")}}
for suite, need in (("humaneval", 162), ("mbpp", 374)):
    g = cs.grade(suite, "code_chat", [{"id": i, "samples": [{"text": f"```python\n{c}\n```"}]} for i, c in refs[suite].items()])
    n = sum(x[0] for x in g); print(suite, "reference solutions passing:", n, "/", len(g), flush=True)
    assert n >= need, "this machine is too slow or busy to grade fairly"
P
cat > /content/grade50.sh <<'T'
set -e
python /content/refcheck.py
for s in humaneval mbpp lcb; do python scripts/analyze_v2.py compare --name code_teacher --suite $s --arms base=code_7b rl=rl_code_7b; done
tar czf results/step1_teacher_eval/grades_code.tgz -C results/step1_teacher_eval $(cd results/step1_teacher_eval; ls -d grades_v2/*__code_dev__* grades_v2/*__humaneval__* grades_v2/*__mbpp__* grades_v2/*__lcb__*)
echo GRADED
T
setsid nohup bash /content/grade50.sh > /content/logs/grade50.log 2>&1 &
