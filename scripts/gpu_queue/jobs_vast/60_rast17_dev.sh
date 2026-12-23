export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1  # everything is on disk by now; an online look-up hung for minutes once
# checks the engine against the formula, then all temperatures in one queue. Each file is saved when its answers are there,
# and a new try skips the finished ones. 192 answers at once fill the memory left beside the three models
R="python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo --teacher-base Qwen/Qwen2.5-7B --name rast_7b_1.7b --stage dev --temperature 0.7 1.0 0.5 0.3 0 --n 4 --check"
$R --max-seqs 192 --host-embed --gpu-mem-util 0.95 --max-batch-tokens 4096 || $R --max-seqs 192 || $R --max-seqs 96 || $R || $R --eager
