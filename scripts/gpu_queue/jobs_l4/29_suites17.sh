# other maths benchmarks, at the settings chosen on held-out problems in jobs 18 to 20
S="python scripts/analyze_v2.py setting --student student_1.7b --rast rast_7b_1.7b --arm"
b=$($S base); T="base=$b"; A=base
for a in port dpo sft; do t=$($S $a); T="$T $a=$t"; for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/7b_1.7b/${a}_s$s.pt"; done; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite gsm8k amc23 aime olympiad --settings $b --at $T --arms $A
for b in gsm8k amc23 aime olympiad; do python scripts/analyze_v2.py compare --name 1.7b --suite $b --arms base=student_1.7b "port=student_1.7b+port_s*" "dpo=student_1.7b+dpo_s*" "sft=student_1.7b+sft_s*"; done
