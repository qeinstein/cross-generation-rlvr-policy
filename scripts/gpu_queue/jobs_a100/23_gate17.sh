# first the comparison that does not need RAST, so it is reported even if RAST failed
python scripts/analyze_v2.py compare --name no_rast_1.7b --arms "dpo=student_1.7b+dpo_s*" "port=student_1.7b+port_s*" "sft=student_1.7b+sft_s*" base=student_1.7b
python scripts/analyze_v2.py gate --student student_1.7b --rast rast_7b_1.7b
