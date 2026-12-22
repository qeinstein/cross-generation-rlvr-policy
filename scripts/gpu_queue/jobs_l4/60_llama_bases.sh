G="simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0"
for m in llama_8b rl_llama_8b; do python scripts/eval_v2.py --parts 2 --model $m --suite dev --settings $G --arms base --then confirm; done
