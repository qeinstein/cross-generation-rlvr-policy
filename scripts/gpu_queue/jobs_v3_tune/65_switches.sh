# fixes 3 and 4, each added alone to the best port build so far
best() { python scripts/analyze_v2.py tune --student student_1.7b --names "$@"; }
O=results/adapters_v2/7b_1.7b; F="p3_lr1e-3_e12_tf32 p3_lr2e-3_e12_tf32 p3_lr2e-3_e12_loops_tf32 p3_lr1e-3_e6_tf32 p3_round2_both p3_round2_new"
p=$(best $F); echo "best port build so far: $p"
P="--pair 7b_1.7b --seeds 42 --pass-tokens 0 --arm port --like $p"
printf '%s\n' "$P --name p3_union --support union" "$P --name p3_mix --loss mix" "$P --name p3_weight --weight-power 0.5" > /content/fits65.txt
python -u scripts/compile_v2.py fit-many /content/fits65.txt
A=""; for y in p3_union p3_mix p3_weight; do A="$A ${y}_s42=$O/${y}_s42.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
p=$(best $F p3_union p3_mix p3_weight)
d=$(best dpo_lr1e-4 dpo_lr3e-4 dpo_lr1e-3 d3_lr1e-4_e3 d3_lr3e-4_e3 d3_lr3e-4_b0.03 d3_lr3e-4_norm d3_lr2e-4_e6 d3_lr3e-4_e12 d3_lr1e-3_e3 d3_lr3e-4_b0.3 d3_round2_both d3_round2_new)
s=$(best sft_lr3e-4 sft_lr1e-3 s3_lr1e-4_e6 s3_lr1e-4_e12 s3_lr3e-4_e3 s3_lr3e-4_e12 s3_lr5e-4_e6 s3_lr1e-3_e3 s3_lr2e-3_e3 s3_lr2e-4_e6 s3_lr5e-4_e3 s3_lr5e-4_e12 s3_lr1e-3_e12)
echo "chosen: port $p, dpo $d, sft $s"
# Stop here. Lock PREREGISTERED_V3.json before building seeds 123 and 456 and before any MATH-500 run.
# If a second round won, seeds 123 and 456 need their first round and its answers (rollouts --source after_NAME) first.
# Copy the three chosen builds to new names first (port3, dpo3, sft3): the final runs use 2 held-out samples per seed, not 4.
