# the numbers the first-step rule of PREREGISTERED_V3_DRAFT.json needs: RAST's best held-out score and RAST - dpo
python scripts/analyze_v2.py compare --name v3_first_step --suite dev --arms "rast=rast_7b_1.7b_float16" "dpo=student_1.7b+dpo_s*" "sft=student_1.7b+sft_s*" "port=student_1.7b+port_s*" "base=student_1.7b"
