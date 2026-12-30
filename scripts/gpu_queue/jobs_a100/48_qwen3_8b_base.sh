G=""; for p in olmo simplerl harness; do for t in 0 0.3 0.5 0.7 1.0; do G="$G $p:$t"; done; done
python scripts/eval_v2.py --parts 4 --model qwen3_8b --suite dev --settings $G --arms base --then confirm --knowledge
