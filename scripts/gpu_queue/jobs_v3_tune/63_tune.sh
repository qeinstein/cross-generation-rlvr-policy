# compiler v3, held-out problems only, seed 42, every build judged at its own best temperature. Thirteen builds per method,
# first version and jobs 63 to 65 together: port 4 old + 4 + 2 + 3; dpo 3 old + 8 + 2; sft 2 old + 11
P="--pair 7b_1.7b --seeds 42 --pass-tokens 0"
cat > /content/fits63.txt <<T
$P --arm port --name p3_lr1e-3_e12_tf32 --teacher-dtype float32 --reshuffle --clean --lr 1e-3 --epochs 12
$P --arm port --name p3_lr2e-3_e12_tf32 --teacher-dtype float32 --reshuffle --clean --lr 2e-3 --epochs 12
$P --arm port --name p3_lr2e-3_e12_loops_tf32 --teacher-dtype float32 --reshuffle --lr 2e-3 --epochs 12
$P --arm port --name p3_lr1e-3_e6_tf32 --teacher-dtype float32 --reshuffle --clean --lr 1e-3 --epochs 6
$P --arm dpo --name d3_lr1e-4_e3 --lr 1e-4 --epochs 3
$P --arm dpo --name d3_lr3e-4_e3 --lr 3e-4 --epochs 3
$P --arm dpo --name d3_lr3e-4_b0.03 --lr 3e-4 --beta 0.03
$P --arm dpo --name d3_lr3e-4_norm --lr 3e-4 --beta 5 --length-normalize
$P --arm sft --name s3_lr1e-4_e6 --lr 1e-4 --epochs 6
$P --arm sft --name s3_lr1e-4_e12 --lr 1e-4 --epochs 12
$P --arm sft --name s3_lr3e-4_e3 --lr 3e-4 --epochs 3
$P --arm sft --name s3_lr3e-4_e12 --lr 3e-4 --epochs 12
$P --arm sft --name s3_lr5e-4_e6 --lr 5e-4 --epochs 6
$P --arm sft --name s3_lr1e-3_e3 --lr 1e-3 --epochs 3
$P --arm sft --name s3_lr2e-3_e3 --lr 2e-3 --epochs 3
$P --arm sft --name s3_lr2e-4_e6 --lr 2e-4 --epochs 6
$P --arm sft --name s3_lr5e-4_e3 --lr 5e-4 --epochs 3
$P --arm sft --name s3_lr5e-4_e12 --lr 5e-4 --epochs 12
$P --arm sft --name s3_lr1e-3_e12 --lr 1e-3 --epochs 12
$P --arm dpo --name d3_lr2e-4_e6 --lr 2e-4 --epochs 6
$P --arm dpo --name d3_lr3e-4_e12 --lr 3e-4 --epochs 12
$P --arm dpo --name d3_lr1e-3_e3 --lr 1e-3 --epochs 3
$P --arm dpo --name d3_lr3e-4_b0.3 --lr 3e-4 --beta 0.3
T
python -u scripts/compile_v2.py fit-many /content/fits63.txt
for g in "p3_lr1e-3_e12_tf32 p3_lr2e-3_e12_tf32 p3_lr2e-3_e12_loops_tf32 p3_lr1e-3_e6_tf32" "d3_lr1e-4_e3 d3_lr3e-4_e3 d3_lr3e-4_b0.03 d3_lr3e-4_norm d3_lr2e-4_e6 d3_lr3e-4_e12 d3_lr1e-3_e3 d3_lr3e-4_b0.3 dpo_lr1e-4 dpo_lr3e-4 dpo_lr1e-3" "s3_lr1e-4_e6 s3_lr1e-4_e12 s3_lr3e-4_e3 s3_lr3e-4_e12 s3_lr5e-4_e6 s3_lr1e-3_e3 s3_lr2e-3_e3 s3_lr2e-4_e6 s3_lr5e-4_e3 s3_lr5e-4_e12 s3_lr1e-3_e12 sft_lr3e-4 sft_lr1e-3"; do
  A=""; for f in $g; do A="$A ${f}_s42=results/adapters_v2/7b_1.7b/${f}_s42.pt"; done
  python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
done
