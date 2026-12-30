A=""; for a in port port_r2 port_r4 port_r8 port_r16 sharpen shuffled; do for s in 42 123 456; do A="$A ${a}_s$s=results/adapters_v2/7b_1.7b/${a}_s$s.pt"; done; done
python scripts/eval_v2.py --parts 2 --model student_1.7b --suite dev --settings simplerl:0 simplerl:0.3 simplerl:0.5 simplerl:0.7 simplerl:1.0 --arms base $A --check --then confirm --knowledge
python scripts/analyze_v2.py knowledge --name 1.7b --student student_1.7b --arms port port_r2 port_r4 port_r8 port_r16 sharpen shuffled
