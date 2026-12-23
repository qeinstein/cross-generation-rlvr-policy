# is there room above the teacher when the student is as strong? The same 7B shift at decode time on Qwen3-8B-Base.
# Gate, fixed before the run: RAST at least 3 points above the 7B teacher (float16) -> build port, SFT and DPO on this pair; less -> no
while pgrep -f "hf download Qwen/Qwen3-8B-Base" >/dev/null; do sleep 3; done
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python scripts/run_rast.py --student Qwen/Qwen3-8B-Base --teacher-rl hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo --teacher-base Qwen/Qwen2.5-7B --name rast_7b_8b_float16 --stage dev --n 4 --check --dtype float16 --max-seqs 128 --host-embed --gpu-mem-util 0.95 --max-batch-tokens 4096 --temperature 0.5 0.7
export RLVR_EVAL_DIR=results/step1_teacher_eval_f16
for m in teacher_7b qwen3_8b; do
  python scripts/eval_v2.py --parts 2 --model $m --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms base --n 4 --dtype float16
done
