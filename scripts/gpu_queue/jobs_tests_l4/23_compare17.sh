python scripts/analyze_v2.py compare --name no_rast_1.7b --arms "dpo=student_1.7b+dpo_s*" "port=student_1.7b+port_s*" "sft=student_1.7b+sft_s*" base=student_1.7b
python scripts/analyze_v2.py compare --name no_rast_vs_base_1.7b --arms base=student_1.7b "port=student_1.7b+port_s*" "dpo=student_1.7b+dpo_s*" "sft=student_1.7b+sft_s*"
