t=$(python scripts/analyze_v2.py setting --student student_1.7b --rast rast_7b_1.7b --arm rast)
python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo --teacher-base Qwen/Qwen2.5-7B --name rast_7b_1.7b --stage confirm --temperature ${t#*:} --n 8
