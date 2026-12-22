A=""; for f in results/adapters_v2/14b_14b/{port_m,sft_lr,dpo_lr}*_s42.pt; do A="$A $(basename $f .pt)=$f"; done
python scripts/eval_v2.py --parts 4 --model student --suite dev --settings simplerl:0.7 simplerl:1.0 --arms $A --n 4 --check
