A=""; for f in results/adapters_v2/7b_1.7b/{port_m,sft_lr,dpo_lr}*_s42.pt; do A="$A $(basename $f .pt)=$f"; done
python scripts/eval_v2.py --model student_1.7b --suite dev --settings simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
