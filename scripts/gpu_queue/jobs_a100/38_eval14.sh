A=""; for a in port dpo sft; do for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/14b_14b/${a}_s$s.pt"; done; done
python scripts/eval_v2.py --parts 4 --model student --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --check --then confirm gsm8k amc23 aime olympiad --knowledge
python scripts/eval_v2.py --parts 4 --model student --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 harness:0 harness:0.3 harness:0.5 harness:0.7 harness:1.0 --arms base --then confirm gsm8k amc23 aime olympiad --knowledge
for b in confirm gsm8k amc23 aime olympiad; do python scripts/analyze_v2.py compare --name 14b --suite $b --arms base=student "port=student+port_s*" "dpo=student+dpo_s*" "sft=student+sft_s*"; done
python scripts/analyze_v2.py knowledge --name 14b --student student --arms port dpo sft
