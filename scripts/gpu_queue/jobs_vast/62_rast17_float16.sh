export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# RAST with the RL teacher as it is stored. In bf16 most changed weights return to the base value and the RL effect (KL) falls by a third.
# float16 has 8 times finer steps; the check compares it with float32. bf16 is run by hand, only if that check fails
R="python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo --teacher-base Qwen/Qwen2.5-7B --stage dev --temperature 0.7 1.0 0.5 0.3 0 --n 4 --check --max-seqs 192 --host-embed --gpu-mem-util 0.95 --max-batch-tokens 4096"
$R --name rast_7b_1.7b_float16 --dtype float16
