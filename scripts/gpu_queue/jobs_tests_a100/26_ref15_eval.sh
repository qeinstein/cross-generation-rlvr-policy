A=""; for a in port dpo; do for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/7b_1.5b/${a}_s$s.pt"; done; done
python scripts/eval_v2.py --parts 2 --model q25_1.5b --suite dev --settings abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0 --arms base $A --check --then confirm --knowledge
python scripts/analyze_v2.py compare --name rl_reference_1.5b --reference rl --arms base=q25_1.5b "port=q25_1.5b+port_s*" "dpo=q25_1.5b+dpo_s*" rl=rl_1.5b
python scripts/analyze_v2.py knowledge --name 1.5b --student q25_1.5b --arms port dpo
