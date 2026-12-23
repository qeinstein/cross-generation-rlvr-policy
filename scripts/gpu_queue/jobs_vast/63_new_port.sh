export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO  # no kernels downloaded by transformers during training
# the first four builds of the repaired compiler (the port lines of jobs_v3_tune/63_tune.sh), with the shift measured on the teachers
# in float32. The last line is a control, never chosen: the first build with the bf16 teachers every earlier adapter had.
# Held-out problems only, seed 42
P="--pair 7b_1.7b --seeds 42 --pass-tokens 0 --arm port --reshuffle"
cat > /content/fits63.txt <<T
$P --name p3_lr1e-3_e12_tf32 --teacher-dtype float32 --clean --lr 1e-3 --epochs 12
$P --name p3_lr2e-3_e12_tf32 --teacher-dtype float32 --clean --lr 2e-3 --epochs 12
$P --name p3_lr2e-3_e12_loops_tf32 --teacher-dtype float32 --lr 2e-3 --epochs 12
$P --name p3_lr1e-3_e6_tf32 --teacher-dtype float32 --clean --lr 1e-3 --epochs 6
$P --name p3_lr1e-3_e12 --clean --lr 1e-3 --epochs 12
T
python -u scripts/compile_v2.py fit-many /content/fits63.txt || echo "SOME BUILDS FAILED: scoring the others"
A=""; for f in p3_lr1e-3_e12_tf32 p3_lr2e-3_e12_tf32 p3_lr2e-3_e12_loops_tf32 p3_lr1e-3_e6_tf32 p3_lr1e-3_e12; do p=results/adapters_v2/7b_1.7b/${f}_s42; [ ! -e $p.json ] || A="$A ${f}_s42=$p.pt"; done
[ -n "$A" ] || { echo "NO BUILD WORKED"; exit 1; }
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
[ $(wc -w <<<"$A") = 5 ]  # marks the job as failed if a build is missing
