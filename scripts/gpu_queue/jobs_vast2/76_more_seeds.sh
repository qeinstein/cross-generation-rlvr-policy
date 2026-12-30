export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# Test 4: seeds 123 and 456 of the 1024-prompt builds, one seed at a time so that a finished seed is complete
D=results/adapters_v2/7b_1.7b
for s in 123 456; do
P="--pair 7b_1.7b --seeds $s --n-prompts 1024"
python scripts/compile_v2.py rollouts $P --source student
python scripts/compile_v2.py rollouts $P --source teacher_f16
A="$P --clean --cut-after-box --epochs 3 --pass-tokens 0"
cat > /content/fits76_$s.txt <<L
$A --arm port --name p4_n1024_e3 --teacher-dtype float16 --cache-batch 16 --reshuffle --lr 1e-3
$A --arm sft --name s4_n1024_e3 --teacher-answers teacher_f16 --lr 1e-3
$A --arm dpo --name d4_n1024_e3 --teacher-answers teacher_f16 --lr 3e-4
L
python -u scripts/compile_v2.py fit-many /content/fits76_$s.txt
A=""; for f in p4 s4 d4; do A="$A ${f}_n1024_e3_s$s=$D/${f}_n1024_e3_s$s.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
done
