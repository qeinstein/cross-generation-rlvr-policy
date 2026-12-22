for s in student teacher; do python scripts/compile_v2.py rollouts --pair 7b_1.5b --source $s --seeds 42 123 456; done
P="--pair 7b_1.5b --seeds 42 123 456 --pass-tokens 0"
printf '%s\n' "$P --arm port --like 7b_1.7b/port" "$P --arm dpo --like 7b_1.7b/dpo" > /content/fits25.txt
python -u scripts/compile_v2.py fit-many /content/fits25.txt
