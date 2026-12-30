# the bf16 half of scripts/float16_check.py; the same files are part of job 24, which then skips them
python scripts/eval_v2.py --model q25_1.5b --suite dev --settings simplerl:0.7 simplerl:1.0 abel:0.7 abel:1.0 --arms base
