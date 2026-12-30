export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# the adapter closes 90% of the KL on its 256 training answers and 22% on unseen ones: 1024 prompts for 3 epochs, 4096 for 2.
# Teachers in float16: 0.02% away from the float32 target and six times faster. Text after the boxed answer is cut
P="--pair 7b_1.7b --seeds 42"; D=results/adapters_v2/7b_1.7b
python scripts/compile_v2.py rollouts $P --source student --n-prompts 1024
python scripts/compile_v2.py rollouts $P --source student --n-prompts 4096
A="$P --arm port --teacher-dtype float16 --cache-batch 16 --reshuffle --clean --cut-after-box --lr 1e-3 --pass-tokens 0"
cat > /content/fits68.txt <<L
$A --name p4_n1024_e3 --n-prompts 1024 --epochs 3
$A --name p4_n4096_e2 --n-prompts 4096 --epochs 2
L
python -u scripts/compile_v2.py fit-many /content/fits68.txt
N="p4_n4096_e2_s42 p4_n1024_e3_s42"
python scripts/compile_v2.py kl --pair 7b_1.7b --names $N p3_lr1e-3_e6_tf32_s42 p3_lr1e-3_e12_tf32_s42 port_s42 --teacher-dtype float16 --on student --on-seed 123 --unseen-by 42 4096
A=""; for f in $N; do A="$A $f=$D/$f.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
