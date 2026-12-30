export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# RL shift of another model family: Llama-3.1-8B-SimpleRL-Zoo -> Qwen3-1.7B-Base. Held-out problems only, seed 42, three builds per
# method. All three learn from the unrounded teacher: the port from float32 log-probs, SFT and DPO from its float16 answers
D=results/adapters_v2/llama8b_1.7b; mkdir -p $D
# the plain student's answers do not depend on the teacher: same student, prompt, problems and seed
cp -n results/adapters_v2/7b_1.7b/cache_rollouts_student_s42_m2048.pt $D/
python scripts/compile_v2.py rollouts --pair llama8b_1.7b --source teacher_f16 --seeds 42
P="--pair llama8b_1.7b --seeds 42 --pass-tokens 0"; T="--teacher-answers teacher_f16"
cat > /content/fits70.txt <<L
$P --arm port --name ll_port_lr1e-3 --teacher-dtype float32 --reshuffle --clean --lr 1e-3 --epochs 12
$P --arm port --name ll_port_lr2e-3 --teacher-dtype float32 --reshuffle --clean --lr 2e-3 --epochs 12
$P --arm port --name ll_port_lr2e-3_data --teacher-dtype float32 --reshuffle --clean --lr 2e-3 --epochs 12 --init data
$P --arm sft --name ll_sft_lr3e-4 $T --lr 3e-4
$P --arm sft --name ll_sft_lr1e-3 $T --lr 1e-3
$P --arm sft --name ll_sft_lr1e-3_data $T --lr 1e-3 --init data
$P --arm dpo --name ll_dpo_lr1e-4 $T --lr 1e-4
$P --arm dpo --name ll_dpo_lr3e-4 $T --lr 3e-4
$P --arm dpo --name ll_dpo_lr3e-4_data $T --lr 3e-4 --init data
L
python -u scripts/compile_v2.py fit-many /content/fits70.txt || echo "SOME BUILDS FAILED: scoring the others"
A=""; for f in $(sed 's/.*--name \([^ ]*\).*/\1/' /content/fits70.txt); do p=$D/${f}_s42; [ ! -e $p.json ] || A="$A ${f}_s42=$p.pt"; done
[ -n "$A" ] || { echo "NO BUILD WORKED"; exit 1; }
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
[ $(wc -w <<<"$A") = 9 ]  # marks the job as failed if a build is missing
