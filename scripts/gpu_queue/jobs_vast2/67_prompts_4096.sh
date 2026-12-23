export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# the adapter closes 90% of the KL on its 256 training answers and 22% on unseen ones. Sixteen times the prompts, two passes
P="--pair 7b_1.7b --seeds 42 --n-prompts 4096"; D=results/adapters_v2/7b_1.7b
python scripts/compile_v2.py rollouts $P --source student
python -u scripts/compile_v2.py fit $P --arm port --name p4_n4096_e2 --teacher-dtype float16 --reshuffle --clean --cut-after-box --lr 1e-3 --epochs 2 --pass-tokens 0 --cache-batch 16
N="p4_n4096_e2_s42 p4_n1024_e3_s42 p4_n256_e12_s42"
python scripts/compile_v2.py kl --pair 7b_1.7b --names $N p3_lr1e-3_e6_tf32_s42 --teacher-dtype float16 --on student --on-seed 123 --unseen-by 42 4096
A=""; for f in $N; do A="$A $f=$D/$f.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
