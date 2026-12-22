A=""; for s in 42 123 456; do A="$A port_s$s=results/adapters_v2/7b_llama8b/port_s$s.pt"; done
python scripts/eval_v2.py --parts 2 --model llama_8b --suite dev --settings abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0 --arms $A --check --then confirm --knowledge
A=""; for s in 42 123 456; do A="$A lport_s$s=results/adapters_v2/llama8b_1.7b/port_s$s.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --check --then confirm --knowledge
python scripts/analyze_v2.py compare --name rl_reference_llama8b --reference rl --arms base=llama_8b "port=llama_8b+port_s*" rl=rl_llama_8b
python scripts/analyze_v2.py compare --name llama_teacher_1.7b --reference rast --arms base=student_1.7b "llama_port=student_1.7b+lport_s*" "qwen_port=student_1.7b+port_s*" rast=rast_7b_1.7b
