export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# second round for the port: the same target, now also on the answers its first adapter writes. Then all three on the held-out problems
P="--pair 7b_1.7b --seeds 42 --n-prompts 1024"; D=results/adapters_v2/7b_1.7b
python scripts/compile_v2.py rollouts $P --source after_p4_n1024_e3
python -u scripts/compile_v2.py fit $P --arm port --name p4_n1024_round2 --answers student after_p4_n1024_e3 --teacher-dtype float16 --cache-batch 16 --reshuffle --clean --cut-after-box --lr 1e-3 --epochs 2 --pass-tokens 0
A=""; for f in p4_n1024_round2 s4_n1024_e3 d4_n1024_e3; do [ ! -e $D/${f}_s42.json ] || A="$A ${f}_s42=$D/${f}_s42.pt"; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
