for p in 7b_llama8b llama8b_1.7b; do python scripts/compile_v2.py rollouts --pair $p --source student --seeds 42 123 456; done
printf '%s\n' "--pair 7b_llama8b --arm port --like 7b_1.7b/port --seeds 42 123 456 --cache-batch 4 --pass-tokens 0" "--pair llama8b_1.7b --arm port --like 7b_1.7b/port --seeds 42 123 456 --cache-batch 4 --pass-tokens 0" > /content/fits32.txt
python -u scripts/compile_v2.py fit-many /content/fits32.txt
