export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# is 256 prompts too few? 1024 prompts for 3 epochs: as many steps as 256 for 12. Text after the boxed answer is cut.
# p4_256 is the same recipe on the first 256 prompts, so the two differ only in the number of prompts
P="--pair 7b_1.7b --seeds 42"
python scripts/compile_v2.py rollouts $P --source student --n-prompts 1024
A="$P --arm port --teacher-dtype float32 --reshuffle --clean --cut-after-box --lr 1e-3 --pass-tokens 0"
cat > /content/fits66.txt <<L
$A --name p4_n1024_e3 --n-prompts 1024 --epochs 3
$A --name p4_n256_e12 --epochs 12
L
python -u scripts/compile_v2.py fit-many /content/fits66.txt
python scripts/compile_v2.py kl --pair 7b_1.7b --names p4_n1024_e3_s42 p4_n256_e12_s42 p3_lr1e-3_e6_tf32_s42 --on student --on-seed 123
