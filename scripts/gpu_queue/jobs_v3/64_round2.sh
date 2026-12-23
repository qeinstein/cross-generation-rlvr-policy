# second round for port, and the same for dpo so that it gets the same chance. Held-out problems only, seed 42
best() { python scripts/analyze_v2.py tune --student student_1.7b --names "$@"; }
p=$(best p3_lr1e-3_e12 p3_lr2e-3_e12 p3_lr4e-3_e12 p3_lr2e-3_e6)
d=$(best dpo_lr1e-4 dpo_lr3e-4 dpo_lr1e-3 d3_lr1e-4_e3 d3_lr3e-4_e3)
echo "best first rounds: $p $d"
A=""; : > /content/fits64.txt
for x in "port $p p3_round2" "dpo $d d3_round2"; do set -- $x
  python scripts/compile_v2.py rollouts --pair 7b_1.7b --source after_$2 --seeds 42
  echo "--pair 7b_1.7b --seeds 42 --pass-tokens 0 --arm $1 --like $2 --name $3 --answers student after_$2" >> /content/fits64.txt
  A="$A $3_s42=results/adapters_v2/7b_1.7b/$3_s42.pt"
done
python -u scripts/compile_v2.py fit-many /content/fits64.txt
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
echo "port: $(best $p p3_round2)   dpo: $(best $d d3_round2)   sft: $(best sft_lr3e-4 sft_lr1e-3 s3_lr3e-4_e3 s3_lr1e-3_e3)"
# Stop here. Write and lock PREREGISTERED_V3.json before building seeds 123 and 456 and before any MATH-500 run.
