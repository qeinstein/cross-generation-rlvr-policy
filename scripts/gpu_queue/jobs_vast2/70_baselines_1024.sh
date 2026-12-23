export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# SFT and DPO with what the port got: 1024 prompts, 3 epochs, the unrounded teacher, cleaned answers. Their best learning rates so far
P="--pair 7b_1.7b --seeds 42 --n-prompts 1024"
python scripts/compile_v2.py rollouts $P --source teacher_f16
A="$P --teacher-answers teacher_f16 --clean --cut-after-box --epochs 3 --pass-tokens 0"
cat > /content/fits70.txt <<L
$A --arm sft --name s4_n1024_e3 --lr 1e-3
$A --arm dpo --name d4_n1024_e3 --lr 3e-4
L
python -u scripts/compile_v2.py fit-many /content/fits70.txt
