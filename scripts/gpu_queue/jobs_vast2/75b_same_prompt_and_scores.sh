export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# Test 2 after the audit: all three models read the same prompt, and both controls are built on this pair too. Then every arm is scored
Q=results/adapters_v2/7b_llama8b; D=results/adapters_v2/7b_llama8b_same; mkdir -p $D
cp -n $Q/cache_rollouts_student_s42_m2048_n1024.pt $D/  # the plain student's answers: same student, prompt, problems and seed
cat > /content/fits75b.txt <<L
--pair 7b_llama8b_same --seeds 42 --n-prompts 1024 --clean --cut-after-box --epochs 3 --pass-tokens 0 --arm port --name a4_port --teacher-dtype float16 --cache-batch 16 --reshuffle --lr 1e-3
--pair 7b_llama8b_same --seeds 42 --pass-tokens 0 --cache-batch 16 --arm port --like a4_port --shift shuffled --name a4_shuffled
--pair 7b_llama8b_same --seeds 42 --pass-tokens 0 --cache-batch 16 --arm port --like a4_port --shift sharpen --name a4_sharpen
L
python -u scripts/compile_v2.py fit-many /content/fits75b.txt || echo "NOT ALL FITS"
A="base"; for f in $D/a4_port $D/a4_shuffled $D/a4_sharpen $Q/q4_sft $Q/q4_dpo $Q/q4_port; do [ ! -e ${f}_s42.json ] || A="$A $(basename $f)_s42=${f}_s42.pt"; done
T="--parts 2 --suite dev --settings abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0 --n 4"
python scripts/eval_v2.py $T --model llama_8b --arms $A --check
python scripts/eval_v2.py $T --model rl_llama_8b
