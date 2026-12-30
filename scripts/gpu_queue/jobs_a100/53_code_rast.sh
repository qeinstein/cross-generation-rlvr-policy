R="python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl TIGER-Lab/AceCoder-Qwen2.5-Coder-7B-Ins-Rule --teacher-base Qwen/Qwen2.5-Coder-7B-Instruct --name rast_code_1.7b"
C="$R --stage code_dev --prompt code_chat --temperature 1.0 --limit 60 --n 2 --check"
$C --host-embed --max-seqs 88 || $C --host-embed --max-seqs 56 || $C || $C --eager
$R --stage code_dev --prompt code_chat code_completion --temperature 0 0.3 0.5 0.7 1.0 --n 4 --then humaneval mbpp lcb
# running the answers only needs the CPU: do it beside the next job
cat > /content/grade53.sh <<'T'
set -e
while pgrep -f "[g]rade52.sh" >/dev/null; do sleep 5; done
for s in humaneval mbpp lcb; do python scripts/analyze_v2.py compare --name code_1.7b --suite $s --reference rast --arms base=student_1.7b "port=student_1.7b+cport_s*" "sft=student_1.7b+csft_s*" "dpo=student_1.7b+cdpo_s*" rast=rast_code_1.7b; done
tar czf results/step1_teacher_eval/grades_code.tgz -C results/step1_teacher_eval $(cd results/step1_teacher_eval; ls -d grades_v2/*__code_dev__* grades_v2/*__humaneval__* grades_v2/*__mbpp__* grades_v2/*__lcb__*)
echo GRADED
T
setsid nohup bash /content/grade53.sh > /content/logs/grade53.log 2>&1 &
