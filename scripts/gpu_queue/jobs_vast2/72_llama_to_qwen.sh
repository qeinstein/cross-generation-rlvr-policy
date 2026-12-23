export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# RL shift of another model family: Llama-3.1-8B-SimpleRL-Zoo -> Qwen3-1.7B-Base. Held-out problems, seed 42, one build per method with
# the recipe that worked best on the Qwen pair: 1024 prompts, 3 epochs, cleaned answers, unrounded teacher (float16)
D=results/adapters_v2/llama8b_1.7b; mkdir -p $D
# the plain student's answers do not depend on the teacher: same student, prompt, problems and seed
cp -n results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048_n1024.pt $D/
P="--pair llama8b_1.7b --seeds 42 --n-prompts 1024 --clean --cut-after-box --epochs 3 --pass-tokens 0"; T="--teacher-answers teacher_f16"
python scripts/compile_v2.py rollouts --pair llama8b_1.7b --seeds 42 --n-prompts 1024 --source teacher_f16
fit() { python -u scripts/compile_v2.py fit $P "$@"; }
fit --arm port --name ll_port --teacher-dtype float16 --cache-batch 16 --reshuffle --lr 1e-3 || fit --arm port --name ll_port --teacher-dtype float32 --reshuffle --lr 1e-3 || echo "NO PORT"
fit --arm sft --name ll_sft $T --lr 1e-3 || echo "NO SFT"
fit --arm dpo --name ll_dpo $T --lr 3e-4 || echo "NO DPO"
A=""; for f in ll_port ll_sft ll_dpo; do [ ! -e $D/${f}_s42.json ] || A="$A ${f}_s42=$D/${f}_s42.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
