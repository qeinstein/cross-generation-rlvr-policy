export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=NO
# Rest of job 72, one arm at a time: SFT and DPO write long loops, and the credit may end first. Same samples, settings and grading.
D=results/adapters_v2/llama8b_1.7b
for a in ll_port ll_sft ll_dpo; do
  python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms ${a}_s42=$D/${a}_s42.pt --n 4 --check
done
