for s in student teacher; do python scripts/compile_v2.py rollouts --pair code_1.7b --source $s --seeds 42 123 456; done
: > /content/fits51.txt
for a in port sft dpo; do echo "--pair code_1.7b --arm $a --like 7b_1.7b/$a --seeds 42 123 456 --pass-tokens 0" >> /content/fits51.txt; done
python -u scripts/compile_v2.py fit-many /content/fits51.txt
