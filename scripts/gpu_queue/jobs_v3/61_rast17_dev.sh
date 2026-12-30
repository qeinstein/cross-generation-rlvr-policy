# one call per temperature, so a lost machine costs one of them and not all five
for t in 0.7 1.0 0.5 0.3 0; do
  python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo --teacher-base Qwen/Qwen2.5-7B --name rast_7b_1.7b --stage dev --temperature $t --n 4 --gpu-mem-util 0.95
done
