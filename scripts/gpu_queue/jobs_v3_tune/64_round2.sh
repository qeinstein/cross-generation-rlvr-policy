# second round for port and for dpo, with as many steps as the first: both sets of answers at half the epochs, or the new ones only
best() { python scripts/analyze_v2.py tune --student student_1.7b --names "$@"; }
O=results/adapters_v2/7b_1.7b
p=$(best p3_lr1e-3_e12_tf32 p3_lr2e-3_e12_tf32 p3_lr2e-3_e12_loops_tf32 p3_lr1e-3_e6_tf32)
d=$(best dpo_lr1e-4 dpo_lr3e-4 dpo_lr1e-3 d3_lr1e-4_e3 d3_lr3e-4_e3 d3_lr3e-4_b0.03 d3_lr3e-4_norm d3_lr2e-4_e6 d3_lr3e-4_e12 d3_lr1e-3_e3 d3_lr3e-4_b0.3)
echo "best first rounds: $p $d"
A=""; : > /content/fits64.txt
for x in "port $p p3" "dpo $d d3"; do set -- $x
  python scripts/compile_v2.py rollouts --pair 7b_1.7b --source after_$2 --seeds 42
  e=$(python -c "import json; print((json.load(open('$O/$2_s42.json'))['config']['epochs'] + 1) // 2)")
  echo "--pair 7b_1.7b --seeds 42 --pass-tokens 0 --arm $1 --like $2 --name $3_round2_both --answers student after_$2 --epochs $e" >> /content/fits64.txt
  echo "--pair 7b_1.7b --seeds 42 --pass-tokens 0 --arm $1 --like $2 --name $3_round2_new --answers after_$2" >> /content/fits64.txt
  for y in both new; do A="$A $3_round2_${y}_s42=$O/$3_round2_${y}_s42.pt"; done
done
python -u scripts/compile_v2.py fit-many /content/fits64.txt
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
