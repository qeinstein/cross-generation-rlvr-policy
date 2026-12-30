A=""; for a in port sft dpo; do for s in 42 123 456; do A="$A c${a}_s$s=results/adapters_v2/code_1.7b/${a}_s$s.pt"; done; done
G=""; for p in code_chat code_completion; do for t in 0 0.3 0.5 0.7 1.0; do G="$G $p:$t"; done; done
python scripts/eval_v2.py --model student_1.7b --suite code_dev --settings $G --arms $A --check --then humaneval mbpp lcb --knowledge
python scripts/analyze_v2.py knowledge --name code_1.7b --student student_1.7b --arms cport csft cdpo
# grade the test answers beside the RAST job; grades are cached, so job 53 only has RAST's own left
cat > /content/grade52.sh <<'T'
set -e
for s in humaneval mbpp lcb; do python scripts/analyze_v2.py compare --name code_1.7b_adapters --suite $s --arms base=student_1.7b "port=student_1.7b+cport_s*" "sft=student_1.7b+csft_s*" "dpo=student_1.7b+cdpo_s*"; done
echo GRADED
T
setsid nohup bash /content/grade52.sh > /content/logs/grade52.log 2>&1 &
