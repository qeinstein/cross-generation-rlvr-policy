for s in student teacher; do python scripts/compile_v2.py rollouts --pair 14b_14b --source $s --seeds 42 123 456; done
P="--pair 14b_14b --seeds 42 --cache-batch 2 --pass-tokens 0"
cat > /content/fits35.txt <<T
$P --arm port --name port_m2048_c3
$P --arm port --name port_m640_c3 --max-new-tokens 640
$P --arm port --name port_m2048_c1000 --clip 1000
$P --arm port --name port_m640_c1000 --max-new-tokens 640 --clip 1000
$P --arm sft --name sft_lr3e-4
$P --arm sft --name sft_lr1e-3 --lr 1e-3
$P --arm dpo --name dpo_lr1e-4
$P --arm dpo --name dpo_lr3e-4 --lr 3e-4
$P --arm dpo --name dpo_lr1e-3 --lr 1e-3
T
python -u scripts/compile_v2.py fit-many /content/fits35.txt
