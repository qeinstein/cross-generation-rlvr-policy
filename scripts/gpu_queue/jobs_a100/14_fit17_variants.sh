P="--pair 7b_1.7b --seeds 42 --pass-tokens 0"
cat > /content/fits14v.txt <<T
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
python -u scripts/compile_v2.py fit-many /content/fits14v.txt
