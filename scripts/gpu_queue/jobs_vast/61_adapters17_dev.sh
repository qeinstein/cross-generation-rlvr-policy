export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1  # everything is on disk by now; an online look-up hung for minutes once
A=""; for a in port sft dpo; do for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/7b_1.7b/${a}_s$s.pt"; done; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms $A --check
