P="--pair 14b_14b --arm port --like port --seeds 42 123 456 --cache-batch 2 --pass-tokens 0"
for r in 2 4 8 16; do echo "$P --name port_r$r --rank $r"; done > /content/fits41.txt
python -u scripts/compile_v2.py fit-many /content/fits41.txt
A=""; for a in port_r2 port_r4 port_r8 port_r16; do for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/14b_14b/${a}_s$s.pt"; done; done
python scripts/eval_v2.py --parts 4 --model student --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --check --then confirm
python scripts/analyze_v2.py compare --name ranks_14b --arms base=student "r1=student+port_s*" "r2=student+port_r2_s*" "r4=student+port_r4_s*" "r8=student+port_r8_s*" "r16=student+port_r16_s*"
