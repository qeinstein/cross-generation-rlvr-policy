export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# how good the Llama RL teacher and its base are themselves, unrounded, on the same held-out problems
export RLVR_EVAL_DIR=results/step1_teacher_eval_f16
for m in rl_llama_8b llama_8b; do
  python scripts/eval_v2.py --parts 2 --model $m --suite dev --settings abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0 --arms base --n 4 --dtype float16
done
