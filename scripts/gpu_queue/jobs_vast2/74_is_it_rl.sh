export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# Go or stop, test 1 and 3 (PREREGISTERED_V3_DRAFT.json): is it RL's content or only confidence? Does subtracting the base help?
D=results/adapters_v2/7b_1.7b
B="--pair 7b_1.7b --seeds 42 --arm port --like p4_n1024_e3 --pass-tokens 0"
cat > /content/fits74.txt <<L
$B --shift sharpen --name c4_sharpen
$B --shift shuffled --name c4_shuffled
$B --shift teacher --name c4_teacher
L
python -u scripts/compile_v2.py fit-many /content/fits74.txt
A=""; for f in c4_sharpen c4_shuffled c4_teacher; do A="$A ${f}_s42=$D/${f}_s42.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
