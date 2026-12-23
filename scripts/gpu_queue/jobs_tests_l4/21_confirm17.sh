S="python scripts/analyze_v2.py setting --student student_1.7b --rast rast_7b_1.7b --arm"
b=$($S base); T="base=$b"; A=base
for a in port sft dpo; do t=$($S $a); T="$T $a=$t"; for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/7b_1.7b/${a}_s$s.pt"; done; done
echo "settings chosen on held-out problems: $T"
python scripts/eval_v2.py --parts 4 --model student_1.7b --suite confirm --settings $b --at $T --arms $A
