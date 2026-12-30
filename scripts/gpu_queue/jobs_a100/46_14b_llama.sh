python scripts/compile_v2.py rollouts --pair 14b_llama8b --source student --seeds 42 123 456
echo "--pair 14b_llama8b --arm port --like 7b_1.7b/port --seeds 42 123 456 --cache-batch 2 --pass-tokens 0" > /content/fits46.txt
python -u scripts/compile_v2.py fit-many /content/fits46.txt
A=""; for s in 42 123 456; do A="$A port14_s$s=results/adapters_v2/14b_llama8b/port_s$s.pt"; done
python scripts/eval_v2.py --parts 4 --model llama_8b --suite dev --settings abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0 --arms $A --check --then confirm --knowledge
python scripts/analyze_v2.py compare --name 14b_llama8b --reference rl --arms base=llama_8b "port14=llama_8b+port14_s*" "port7=llama_8b+port_s*" rl=rl_llama_8b
