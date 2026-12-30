export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# Go or stop, test 2: a strong RL teacher into another family. Same settings per method as on the Qwen pair
D=results/adapters_v2/7b_llama8b; P="--pair 7b_llama8b --seeds 42 --n-prompts 1024"
python scripts/compile_v2.py rollouts $P --source student
python scripts/compile_v2.py rollouts $P --source teacher_f16
A="$P --clean --cut-after-box --epochs 3 --pass-tokens 0"
python -u scripts/compile_v2.py fit $A --arm port --name q4_port --teacher-dtype float16 --cache-batch 16 --reshuffle --lr 1e-3
python -u scripts/compile_v2.py fit $A --arm sft --name q4_sft --teacher-answers teacher_f16 --lr 1e-3
python -u scripts/compile_v2.py fit $A --arm dpo --name q4_dpo --teacher-answers teacher_f16 --lr 3e-4
T="--parts 2 --suite dev --settings abel:0 abel:0.3 abel:0.5 abel:0.7 abel:1.0 --n 4"
python scripts/eval_v2.py $T --model llama_8b --arms base q4_port_s42=$D/q4_port_s42.pt q4_sft_s42=$D/q4_sft_s42.pt q4_dpo_s42=$D/q4_dpo_s42.pt --check
python scripts/eval_v2.py $T --model rl_llama_8b
