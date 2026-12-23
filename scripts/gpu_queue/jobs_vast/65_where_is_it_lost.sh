export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# distance to the target on answers the adapter never saw: the plain student's (seed 123), and the ones it writes itself
B=p3_lr2e-3_e12_tf32
python scripts/compile_v2.py kl --pair 7b_1.7b --names ${B}_s42 p3_lr1e-3_e12_tf32_s42 --on student --on-seed 123
python scripts/compile_v2.py rollouts --pair 7b_1.7b --source after_$B --seeds 42
python scripts/compile_v2.py kl --pair 7b_1.7b --names ${B}_s42 --on after_$B --on-seed 42
