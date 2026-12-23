export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# how good is the compiler's own training target? RAST with the same limits: shift cut at +-3, the student's top 32 tokens only.
# far below RAST's 87.2: the target loses the signal. Close to it: the adapter does. Then: does it need both limits?
R="python scripts/run_rast.py --student Qwen/Qwen3-1.7B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo --teacher-base Qwen/Qwen2.5-7B --stage dev --n 4 --check --max-seqs 192 --host-embed --gpu-mem-util 0.95 --max-batch-tokens 4096 --dtype float16"
$R --name rast_7b_1.7b_float16_target_clip3_top32 --clip 3 --top 32 --temperature 0 0.7
$R --name rast_7b_1.7b_float16_target_top32 --top 32 --temperature 0
