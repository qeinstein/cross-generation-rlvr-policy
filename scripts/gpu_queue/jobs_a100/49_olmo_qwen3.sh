# plan step 16: a teacher from another family (OLMo) into Qwen3-8B
python scripts/compile_v2.py rollouts --pair olmo_8b --source student --seeds 42 123 456
echo "--pair olmo_8b --arm port --like 7b_1.7b/port --seeds 42 123 456 --cache-batch 2 --pass-tokens 0" > /content/fits49.txt
python -u scripts/compile_v2.py fit-many /content/fits49.txt
A=""; for s in 42 123 456; do A="$A oport_s$s=results/adapters_v2/olmo_8b/port_s$s.pt"; done
G=""; for p in olmo simplerl harness; do for t in 0 0.3 0.5 0.7 1.0; do G="$G $p:$t"; done; done
python scripts/eval_v2.py --parts 4 --model qwen3_8b --suite dev --settings $G --arms $A --check --then confirm --knowledge
python scripts/analyze_v2.py compare --name olmo_qwen3_8b --arms base=qwen3_8b "port=qwen3_8b+oport_s*"
python scripts/analyze_v2.py knowledge --name olmo_8b --student qwen3_8b --arms oport
