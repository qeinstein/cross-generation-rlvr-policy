# the 7B teacher's change put back into its own base: what a small adapter can hold when nothing is lost in the move
python scripts/compile_v2.py rollouts --pair 7b_self --source student --seeds 42 123 456
P="--pair 7b_self --arm port --like 7b_1.7b/port --seeds 42 123 456 --cache-batch 4 --pass-tokens 0"
for r in 1 2 4 8 16; do echo "$P --name port_r$r --rank $r"; done > /content/fits45.txt
python -u scripts/compile_v2.py fit-many /content/fits45.txt
A=""; for r in 1 2 4 8 16; do for s in 42 123 456; do A="$A port_r${r}_s$s=results/adapters_v2/7b_self/port_r${r}_s$s.pt"; done; done
for m in teacher_7b_base teacher_7b; do python scripts/eval_v2.py --parts 4 --model $m --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 harness:0 harness:0.3 harness:0.5 harness:0.7 harness:1.0 --arms base --then confirm; done
python scripts/eval_v2.py --parts 4 --model teacher_7b_base --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --check --then confirm
python scripts/analyze_v2.py compare --name rl_reference_7b --reference rl --arms base=teacher_7b_base "r1=teacher_7b_base+port_r1_s*" "r2=teacher_7b_base+port_r2_s*" "r4=teacher_7b_base+port_r4_s*" "r8=teacher_7b_base+port_r8_s*" "r16=teacher_7b_base+port_r16_s*" rl=teacher_7b
