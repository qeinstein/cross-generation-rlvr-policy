export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# with many prompts the adapter no longer memorises, and closes only half of the KL even on its training answers. Is it the random
# start of lora_A, the learning rate, or rank 1 itself (rank 8 is only a diagnosis)? Judged by the KL on unseen answers, no scoring
A="--pair 7b_1.7b --seeds 42 --arm port --teacher-dtype float16 --cache-batch 16 --reshuffle --clean --cut-after-box --pass-tokens 0 --n-prompts 1024 --epochs 3"
cat > /content/fits69.txt <<L
$A --name p5_data_lr1e-3 --init data --lr 1e-3
$A --name p5_data_lr3e-3 --init data --lr 3e-3
$A --name p5_lr3e-3 --lr 3e-3
$A --name p5_r8_lr1e-3 --rank 8 --lr 1e-3
L
python -u scripts/compile_v2.py fit-many /content/fits69.txt || echo "SOME BUILDS FAILED"
python scripts/compile_v2.py kl --pair 7b_1.7b --names p5_data_lr1e-3_s42 p5_data_lr3e-3_s42 p5_lr3e-3_s42 p4_n1024_e3_s42 p5_r8_lr1e-3_s42 --teacher-dtype float16 --on student --on-seed 123 --unseen-by 42 4096
